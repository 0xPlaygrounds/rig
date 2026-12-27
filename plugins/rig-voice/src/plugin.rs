//! The plugin: a call with agent 33. While it is on, a live model speaks and
//! listens as 33, the orchestrator: with its instructions, its tools for
//! directing agents and its conversation. The microphone always goes to 33,
//! and so does what is typed or sent to it. `/voice` and a key open and close
//! the call. With the provider `pipeline` there is no live model: see
//! the `pipeline` module.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Mutex;

use rig_harness::prelude::*;
use rig_harness::rig_core::calls::Step;
use rig_harness::rig_core::message::ToolFunction;
use rig_harness::rig_ecs::StartupSystems;
use rig_harness::rig_ecs::prompt::system_prompt;
use rig_harness::rig_ecs::session_log::ReflectSaved;
use rig_tui::{
    AppKeyBindingsExt, AppKeyHintsExt, AppStatus, AppStatusPartsExt, FRONT, KeyBinding, KeyHint,
    KeyPressed, Keys, Side, StatusItem, StatusSystems, Tone,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::engine::{self, Config, Down, Handle, Provider, Source, Up};
use crate::pipeline::{self, Doing, Pipeline, SttSettings, TtsSettings};
use crate::trace::Trace;
use crate::{multiplexer, orchestrator, roster, tools};

/// Voice control of rig through a live model: `[voice]` in settings.toml.
#[derive(Default)]
pub struct VoicePlugin;

/// `[voice]` of `RIG_HOME/settings.toml`.
#[derive(Resource, Deserialize, Clone, Debug, Default)]
#[serde(default, deny_unknown_fields)]
pub struct VoiceSettings {
    /// `openai`, `gemini`, `xai` or `pipeline`; `/voice <provider>` changes it for the session.
    pub provider: Option<String>,
    /// Each provider's live model, in place of its default.
    pub openai_model: Option<String>,
    /// OpenAI audio.input.turn_detection, default semantic VAD.
    pub turn_detection: Option<serde_json::Map<String, Value>>,
    pub gemini_model: Option<String>,
    pub xai_model: Option<String>,
    /// The provider's voice, by name, in place of its default, which is a
    /// female voice on each provider (marin, Kore, Ara).
    pub voice: Option<String>,
    /// The key that opens and closes the microphone. Default `ctrl+t`.
    pub key: Option<String>,
    /// Keep listening while a reply plays, for headphones. Off, the
    /// microphone is closed while the speaker sounds.
    pub barge_in: bool,
    /// Speak over a reply on loudspeakers: load PipeWire's echo canceller
    /// while voice is on and take the microphone through it. Needs `pactl`
    /// and a PipeWire sound server; off, nothing changes.
    pub echo_cancel: bool,
    /// How loud the microphone must be to send anything (RMS, 0 to 32767).
    pub gate: Option<u32>,
    /// More instructions for the live model.
    pub instructions: Option<String>,
    /// Do not play the replies.
    pub mute: bool,
    /// A WAV file spoken in the microphone's place, once: for tests.
    pub clip: Option<PathBuf>,
    /// Private directory for a spoken test with `examples/caller`, no devices.
    pub wire: Option<PathBuf>,
    /// Keep the debug trace, `voice/debug.jsonl` in the session's
    /// directory. On unless set to false.
    pub debug: Option<bool>,
    /// Keep everything the microphone takes in as WAV files in the
    /// session's `voice` directory. Off unless set: it records the room.
    pub record: bool,
    /// The two services of the provider `pipeline`.
    pub stt: SttSettings,
    pub tts: TtsSettings,
}

/// Whether the microphone is meant to be open, and to whom. Kept with the
/// session, so `/reload` reopens it.
#[derive(Resource, Reflect, Clone, Debug, Default)]
#[reflect(Resource, Saved)]
pub struct VoiceWanted {
    pub open: bool,
    /// The provider chosen with `/voice`, else the setting's.
    pub provider: Option<String>,
}

/// What `/voice-config` set, over `[voice]` in the settings. Kept with the
/// session, so `/reload` keeps it; a new session starts from the settings.
#[derive(Resource, Reflect, Clone, Debug, Default, PartialEq)]
#[reflect(Resource, Saved)]
pub struct VoiceTuning {
    pub echo_cancel: Option<bool>,
    pub barge_in: Option<bool>,
    pub mute: Option<bool>,
    pub gate: Option<u32>,
}

/// The loudness that opens the microphone's gate unless one is set.
const DEFAULT_GATE: u32 = 350;

impl VoiceTuning {
    /// What `/voice-config` can set: each name and what it does.
    const NAMES: [(&str, &str); 4] = [
        (
            "echo_cancel",
            "on or off: cancel the speaker's echo, so you can speak over a reply on loudspeakers",
        ),
        (
            "barge_in",
            "on or off: keep listening while a reply plays, with nothing cancelled (headphones)",
        ),
        ("mute", "on or off: do not play the replies"),
        (
            "gate",
            "0 to 32767: how loud the microphone must be to send anything",
        ),
    ];

    /// `settings` with what was set here in place of its own.
    fn over(&self, mut settings: VoiceSettings) -> VoiceSettings {
        settings.echo_cancel = self.echo_cancel.unwrap_or(settings.echo_cancel);
        settings.barge_in = self.barge_in.unwrap_or(settings.barge_in);
        settings.mute = self.mute.unwrap_or(settings.mute);
        settings.gate = self.gate.or(settings.gate);
        settings
    }

    /// Every value as it stands and where it is from.
    fn report(&self, settings: &VoiceSettings) -> String {
        let now = self.over(settings.clone());
        let switch = |on: bool| if on { "on" } else { "off" }.to_owned();
        let rows = [
            (switch(now.echo_cancel), self.echo_cancel.is_some()),
            (switch(now.barge_in), self.barge_in.is_some()),
            (switch(now.mute), self.mute.is_some()),
            (
                now.gate.unwrap_or(DEFAULT_GATE).to_string(),
                self.gate.is_some(),
            ),
        ];
        let rows = Self::NAMES
            .iter()
            .zip(rows)
            .map(|((name, what), (value, set))| {
                let from = if set { "set here" } else { "settings" };
                format!("{name} = {value} ({from})  {what}")
            });
        let how = "/voice-config NAME VALUE sets one for this session; NAME default returns it to the settings.";
        format!("Voice:\n{}\n{how}", rows.collect::<Vec<_>>().join("\n"))
    }

    /// Carry out `/voice-config`'s `args` and say what holds now.
    ///
    /// # Errors
    /// Names the word that is not a name or not a value for its name.
    fn set(&mut self, settings: &VoiceSettings, args: &str) -> Result<String, String> {
        let mut words = args.split_whitespace();
        let Some(name) = words.next() else {
            return Ok(self.report(settings));
        };
        let value = words.next();
        if let Some(extra) = words.next() {
            return Err(format!(
                "/voice-config takes a name and one value, not `{extra}` after them"
            ));
        }
        let known = || Self::NAMES.map(|(name, _)| name).join(", ");
        let switch = |value: Option<&str>| match value {
            Some("on" | "true") => Ok(Some(true)),
            Some("off" | "false") => Ok(Some(false)),
            Some("default") => Ok(None),
            other => Err(format!(
                "{name} takes on, off or default, not `{}`",
                other.unwrap_or("")
            )),
        };
        match name {
            "echo_cancel" => self.echo_cancel = switch(value)?,
            "barge_in" => self.barge_in = switch(value)?,
            "mute" => self.mute = switch(value)?,
            "gate" => {
                self.gate = match value {
                    Some("default") => None,
                    other => {
                        let loud = other
                            .and_then(|word| word.parse().ok())
                            .filter(|loud| *loud <= 32_767);
                        let bad = || {
                            format!(
                                "gate takes 0 to 32767 or default, not `{}`",
                                other.unwrap_or("")
                            )
                        };
                        Some(loud.ok_or_else(bad)?)
                    }
                }
            }
            other => return Err(format!("/voice-config knows {}, not `{other}`", known())),
        }
        Ok(self.report(settings))
    }
}

#[derive(Default, PartialEq, Clone, Copy)]
enum Phase {
    #[default]
    Off,
    Connecting,
    Listening,
}

/// The session that runs, if one does.
#[derive(Resource, Default)]
struct Live {
    session: Option<(Provider, Mutex<Handle>)>,
    phase: Phase,
    /// The selection the model knows of.
    announced: Option<Entity>,
    /// It was told something that it has not answered yet.
    owes: bool,
    /// The running session's debug trace.
    trace: Trace,
}

/// The steps of voice's record of calls that a later session has to know of, by id: what may
/// have changed something or was done, and was not told. Saved, so a crash loses none.
#[derive(Resource, Reflect, Serialize, Deserialize, Clone, Debug, Default)]
#[reflect(opaque, Resource, Saved, Default, Clone, Serialize, Deserialize)]
struct OpenCalls(BTreeMap<u64, Step>);

/// Whether steps were kept in an earlier frame, whose end saved them, and the session waits to
/// hear that.
#[derive(Resource, Default)]
struct Unconfirmed(bool);

/// The session may go on with what follows from the steps it had kept.
fn confirm_saved(world: &mut World) {
    if std::mem::take(&mut world.resource_mut::<Unconfirmed>().0) {
        send(world, Down::Saved);
    }
}

/// What was said in a call while 33 worked on a turn, for its conversation
/// once the turn ends. Saved, so a restart meanwhile loses none of it.
#[derive(Resource, Reflect, Serialize, Deserialize, Clone, Debug, Default)]
#[reflect(opaque, Resource, Saved, Default, Clone, Serialize, Deserialize)]
struct Unwritten(Vec<Entry>);

const ITEM: StatusItem = StatusItem::new("voice", Side::Left, 90, 9);
const DEFAULT_KEY: &str = "ctrl+t";

impl Plugin for VoicePlugin {
    fn build(&self, app: &mut App) {
        app.add_setting::<VoiceSettings>("voice")
            .register_type::<VoiceWanted>()
            .register_type::<VoiceTuning>()
            .register_type::<Unwritten>()
            .register_type::<OpenCalls>();
        if !app.is_plugin_added::<crate::MultiplexerPlugin>() {
            app.add_plugins(crate::MultiplexerPlugin);
        }
        app.add_setting::<orchestrator::OrchestratorSettings>("orchestrator");
        orchestrator::install(app);
    }

    fn finish(&self, app: &mut App) {
        if !app.runs_front(FRONT) {
            return;
        }
        app.add_systems(
            Startup,
            orchestrator::seat.after(StartupSystems::FirstAgent),
        );
        let settings = app.world().resource::<VoiceSettings>().clone();
        let key = settings.key.as_deref().unwrap_or(DEFAULT_KEY);
        let keys = key.parse::<Keys>();
        if let Err(why) = &keys {
            let why = format!("voice.key: {why}; use /voice, or set another key");
            app.world_mut().write_message(Notice::error(None, why));
        }
        if let Ok(keys) = keys {
            // Said once, when the app starts.
            let hint = match key {
                DEFAULT_KEY => "Ctrl+T voice",
                key => format!("{key} voice").leak(),
            };
            app.add_key_hint(KeyHint::new(hint, 4));
            let binding = KeyBinding::new(keys, "Voice: open or close the microphone");
            app.add_key_binding(
                binding,
                |_: On<KeyPressed>,
                 mut wanted: ResMut<VoiceWanted>,
                 settings: Res<VoiceSettings>,
                 mut pipeline: ResMut<Pipeline>| {
                    if !pipeline::chosen(&wanted, &settings) {
                        wanted.open = !wanted.open;
                        return;
                    }
                    if !wanted.open {
                        wanted.open = true;
                    }
                    pipeline.press();
                },
            );
        }
        connect(app);
        app.init_resource::<VoiceTuning>()
            .init_resource::<AppStatus>()
            .add_status_part(&ITEM, "Voice: the microphone")
            .add_command(
                "voice",
                "Talk to agent 33: on, off or a provider (openai, gemini, xai, pipeline)",
                voice,
            )
            .add_command(
                "voice-config",
                "Voice settings for this session: alone it lists them; NAME VALUE sets one (echo_cancel, barge_in, mute, gate)",
                voice_config,
            )
            // After what a closing session last said is taken.
            .add_systems(
                Update,
                reconcile.after(tell_changes).before(rig_tui::ChoiceSystems),
            )
            .add_systems(PostUpdate, show.in_set(StatusSystems::Show));
    }
}

/// What joins a running session to 33, in any front.
fn connect(app: &mut App) {
    app.init_resource::<VoiceWanted>()
        .init_resource::<Live>()
        .init_resource::<Unwritten>()
        .init_resource::<OpenCalls>()
        .init_resource::<Unconfirmed>()
        .add_systems(First, confirm_saved)
        .add_observer(tell_result)
        .add_systems(
            Update,
            (
                // Before what comes in for 33: what was said is kept in
                // order, and a session that ended takes nothing.
                pump.before(AgentLoop),
                (pump, tell_changes)
                    .chain()
                    .after(CurrentAgentSystems)
                    .before(rig_tui::ChoiceSystems),
            ),
        )
        // Once every plugin had its say of a message, such as to redact it.
        // The order against the kernel's own fallbacks does not matter.
        .add_systems(
            AgentPass,
            take_over.in_set(GateSystems::Fallback).ambiguous_with_all(),
        );
    pipeline::install(app);
}

/// `/voice [on|off|openai|gemini|xai|pipeline]`; alone it toggles.
fn voice(
    In(args): In<CommandArgs>,
    mut wanted: ResMut<VoiceWanted>,
    mut notices: MessageWriter<Notice>,
) {
    match args.args.trim() {
        "" => wanted.open = !wanted.open,
        "on" => wanted.open = true,
        "off" => wanted.open = false,
        name => match Provider::named(name)
            .map(Provider::name)
            .or(pipeline::named(name))
        {
            Some(provider) => {
                wanted.provider = Some(provider.to_owned());
                wanted.open = true;
            }
            None => {
                let why = "/voice takes on, off, openai, gemini, xai or pipeline";
                notices.write(Notice::error(args.agent, why));
            }
        },
    }
}

/// `/voice-config [NAME VALUE]`; alone it lists what can be set. A change
/// closes a running session, which reopens with it.
fn voice_config(
    In(args): In<CommandArgs>,
    settings: Res<VoiceSettings>,
    mut tuning: ResMut<VoiceTuning>,
    mut notices: MessageWriter<Notice>,
    mut commands: Commands,
) {
    let mut next = tuning.clone();
    match next.set(&settings, &args.args) {
        Ok(report) => notices.write(Notice::info(args.agent, report)),
        Err(why) => notices.write(Notice::error(args.agent, why)),
    };
    if *tuning != next {
        *tuning = next;
        commands.queue(hang_up);
        commands.queue(pipeline::close);
    }
}

/// The provider's API key: the one `/login <provider>` saved, else the
/// environment's.
pub(crate) fn api_key(home: &std::path::Path, provider: Provider) -> Result<String, String> {
    let saved = home
        .join("auth/keys")
        .join(format!("{}.json", provider.name()));
    if let Ok(text) = std::fs::read_to_string(&saved) {
        let key = serde_json::from_str::<Value>(&text).ok();
        let key = key.and_then(|value| Some(value.get("key")?.as_str()?.to_owned()));
        return key.ok_or_else(|| format!("{} holds no key", saved.display()));
    }
    std::env::var(provider.key_env()).map_err(|_| {
        let (name, env) = (provider.name(), provider.key_env());
        format!("no API key for {name}: /login {name}, or set {env}")
    })
}

/// Opens or closes the session as [`VoiceWanted`] says.
fn reconcile(world: &mut World) {
    let wanted = world.resource::<VoiceWanted>().clone();
    let settings = world.resource::<VoiceSettings>().clone();
    let settings = world.resource::<VoiceTuning>().over(settings);
    let piped = pipeline::chosen(&wanted, &settings);
    if !piped || !wanted.open {
        pipeline::close(world);
    }
    let named = wanted.provider.as_deref().or(settings.provider.as_deref());
    let provider = named.map_or(Ok(Provider::OpenAi), |name| {
        Provider::named(name).ok_or_else(|| {
            format!("no provider is called `{name}`; use openai, gemini, xai or pipeline")
        })
    });
    let running = world
        .resource::<Live>()
        .session
        .as_ref()
        .map(|(provider, _)| *provider);
    if running.is_some() && (!wanted.open || running != provider.as_ref().ok().copied()) {
        hang_up(world);
        return;
    }
    if !wanted.open || running.is_some() {
        return;
    }
    if let (Err(why), false) = (&provider, piped) {
        return refuse(world, why);
    }
    let Some(me) = orchestrator::find(world) else {
        return refuse(world, "agent 33, the orchestrator, is not running");
    };
    // Only the pipeline is none of the live providers here.
    let Ok(provider) = provider else {
        if let Err(why) = pipeline::open(world, me, &settings) {
            refuse(world, &why);
        }
        return;
    };
    let model = match provider {
        Provider::OpenAi => &settings.openai_model,
        Provider::Gemini => &settings.gemini_model,
        Provider::Xai => &settings.xai_model,
    };
    let home = world.resource::<RigHome>().0.root().to_path_buf();
    // The session's own files, where it has a directory.
    let paths = world.get_resource::<SessionPaths>();
    let voice_dir = paths.map(|paths| paths.path()).filter(|dir| dir.is_dir());
    let voice_dir = voice_dir.map(|dir| dir.join("voice"));
    let trace = match (&voice_dir, settings.debug.unwrap_or(true)) {
        (Some(dir), true) => Trace::open(&dir.join("debug.jsonl")),
        _ => Trace::default(),
    };
    let record = voice_dir.filter(|_| settings.record);
    let record = record.map(|dir| dir.join(format!("mic-{}.wav", rig_harness::rig_core::now_ms())));
    let model = model
        .clone()
        .unwrap_or_else(|| provider.default_model().to_owned());
    let opened = api_key(&home, provider).and_then(|key| {
        let instructions = instructions(world, me, settings.instructions.as_deref());
        let gate = settings.gate.unwrap_or(DEFAULT_GATE);
        let voice = settings
            .voice
            .clone()
            .unwrap_or_else(|| provider.default_voice().to_owned());
        trace.record(
            "session_open",
            serde_json::json!({
                "provider": provider.name(), "model": model, "voice": voice,
                "gate": gate, "barge_in": settings.barge_in,
                "echo_cancel": settings.echo_cancel, "mute": settings.mute,
                "recording": record.as_ref().map(|file| file.display().to_string()),
                "instructions": instructions,
            }),
        );
        let config = Config {
            provider,
            model,
            voice: Some(voice.clone()),
            key,
            instructions,
            tools: tools::definitions(),
            calls: world.resource::<OpenCalls>().0.values().cloned().collect(),
            source: match (&settings.wire, &settings.clip) {
                (Some(dir), _) => Source::Wire(dir.join("operator.sock")),
                (_, Some(clip)) => Source::Clip(clip.clone()),
                _ => Source::Microphone,
            },
            wire_out: settings.wire.as_ref().map(|dir| dir.join("caller.sock")),
            speaker: !settings.mute,
            barge_in: settings.barge_in,
            echo_cancel: settings.echo_cancel,
            gate,
            turn_detection: settings.turn_detection.clone(),
            recover_bursts: true,
            idle_close: None,
            trace: trace.clone(),
            record,
        };
        let wake = world.resource::<Wake>().clone();
        engine::spawn(config, move || wake.wake()).map_err(|error| error.to_string())
    });
    match opened {
        Ok(handle) => {
            let selected = roster::selected(world);
            let mut live = world.resource_mut::<Live>();
            live.session = Some((provider, Mutex::new(handle)));
            live.phase = Phase::Connecting;
            live.announced = selected;
            live.trace = trace;
        }
        Err(why) => refuse(world, &why),
    }
}

/// Leaves the microphone closed and says why.
fn refuse(world: &mut World, why: &str) {
    world.resource_mut::<VoiceWanted>().open = false;
    pipeline::close(world);
    report(world, why);
}

/// Tells the user what went wrong with the call.
pub(crate) fn report(world: &mut World, why: &str) {
    let agent = world.resource::<ShownAgent>().0;
    world.write_message(Notice::error(agent, format!("Voice: {why}.")));
}

/// Ends the session here. What it was told and did not answer, 33's own model
/// answers.
fn hang_up(world: &mut World) {
    let mut live = world.resource_mut::<Live>();
    (live.session, live.phase) = (None, Phase::Off);
    if !std::mem::take(&mut live.owes) {
        return;
    }
    if let Some(me) = orchestrator::find(world) {
        let text =
            "The call ended before you answered what you were last told above. Answer it now.";
        let owed = Deliver::new(me, text, DeliveryMode::Steer);
        world.trigger(owed.with_author(Author::plugin("rig-voice")));
    }
}

/// Tells the session `down`, if one runs.
fn send(world: &World, down: Down) {
    if let Some((_, handle)) = &world.resource::<Live>().session
        && let Ok(handle) = handle.lock()
    {
        handle.send(down);
    }
}

/// `text` as the model reads it: headed by its author when not the user's own.
fn headed(author: &Author, text: &str) -> String {
    match author.header() {
        Some(header) => format!("{header}\n{text}"),
        None => text.to_owned(),
    }
}

/// `text` by `author`, as the kernel keeps a message delivered to an agent.
fn entry(author: Author, text: &str) -> Entry {
    let entry = Entry::new(message::Message::user(headed(&author, text)));
    match author == Author::user() {
        true => entry,
        false => entry.by(author),
    }
}

/// Adds `entry` to 33's conversation, once no turn of it runs.
fn keep(world: &mut World, entry: Entry) {
    world.resource_mut::<Unwritten>().0.push(entry);
    write_down(world);
}

/// Moves what waits into 33's conversation, unless a turn of it runs. It is
/// left halted, so nothing but the next message starts a turn.
fn write_down(world: &mut World) {
    if world.resource::<Unwritten>().0.is_empty() {
        return;
    }
    let me = orchestrator::find(world);
    let Some(me) = me.filter(|me| world.get::<ActiveTurn>(*me).is_none()) else {
        return;
    };
    let entries = std::mem::take(&mut world.resource_mut::<Unwritten>().0);
    if let Some(mut conversation) = world.get_mut::<Conversation>(me) {
        for entry in entries {
            conversation.push(entry);
        }
        conversation.halt(Halt::Kept);
    }
    multiplexer::keep_unused(world);
}

/// Gives the live model what comes in for 33 while it listens, typed or
/// news, in place of a turn of 33's own model. One that runs finishes first,
/// and takes what comes meanwhile. An attachment still starts a turn: a live
/// session takes text only.
fn take_over(world: &mut World) {
    write_down(world);
    if world.resource::<Live>().phase != Phase::Listening {
        return;
    }
    let me = orchestrator::find(world);
    let Some(me) = me.filter(|me| world.get::<ActiveTurn>(*me).is_none()) else {
        return;
    };
    let mut coming = world.query_filtered::<
        (Entity, &Effect, &Incoming, &ForAgent, &Decision),
        (ReadyToStart, IncomingMessages),
    >();
    let mut taken: Vec<_> = coming
        .iter(world)
        .filter(|(_, _, message, agent, decision)| {
            let mut parts = message.parts.iter();
            agent.0 == me
                && !decision.is_decided()
                && message.command().is_none()
                && parts.all(|part| matches!(part, MessagePart::Text(_)))
                && !message.joined_text().trim().is_empty()
        })
        .map(|(entity, effect, message, ..)| {
            let text = message.joined_text().trim().to_owned();
            let asks = message.mode != DeliveryMode::Inform;
            (effect.id(), entity, message.author.clone(), text, asks)
        })
        .collect();
    taken.sort_unstable_by_key(|(id, ..)| *id);
    // Told as one: each note is answered, and what comes with a message, such
    // as the window it was written in, is no message of its own.
    let several = taken.len() > 1;
    let answer = taken.iter().any(|(.., asks)| *asks);
    let mut told = Vec::new();
    for (_, message, author, text, _) in taken {
        if let Some(mut decision) = world.get_mut::<Decision>(message) {
            decision.decide(Decider::plugin("rig-voice"), Outcome::custom("spoken"));
        }
        told.push(match author.kind {
            AuthorKind::User if several => format!("{FROM_USER} {text}"),
            AuthorKind::User => text.clone(),
            _ => format!("{FROM_RIG} {}", headed(&author, &text)),
        });
        keep(world, entry(author, &text));
    }
    // A live model answers whatever it is told, so what needs no answer, such
    // as that the user stopped an agent, is only kept.
    if answer {
        world.resource_mut::<Live>().owes = true;
        send(world, Down::Note(told.join("\n\n")));
    }
}

/// Takes what the session tells: keeps what was heard and said, and does
/// the model's tool calls.
fn pump(world: &mut World) {
    write_down(world);
    // A terminal backlog still belongs to the screen that received it. Don't
    // switch that screen out from under the remainder of a terminal frame.
    if world
        .get_resource::<rig_tui::PendingInput>()
        .is_some_and(|input| !input.0.is_empty())
    {
        world.resource::<Wake>().wake();
        return;
    }
    let events: Vec<Up> = {
        let live = world.resource::<Live>();
        let Some((_, handle)) = &live.session else {
            return;
        };
        let Ok(handle) = handle.lock() else {
            return;
        };
        handle.up.try_iter().collect()
    };
    for event in events {
        match event {
            Up::Connecting => world.resource_mut::<Live>().phase = Phase::Connecting,
            Up::Listening => world.resource_mut::<Live>().phase = Phase::Listening,
            Up::Heard(text) => {
                world
                    .resource::<Live>()
                    .trace
                    .record("heard", serde_json::json!({"text": text}));
                keep(world, entry(Author::user(), &text));
            }
            Up::Said(text) => {
                world
                    .resource::<Live>()
                    .trace
                    .record("said", serde_json::json!({"text": text}));
                world.resource_mut::<Live>().owes = false;
                keep(world, Entry::new(message::Message::assistant(text)));
            }
            Up::ClaimCheck(text) => {
                let selected = roster::selection(world);
                let live = world.resource::<Live>();
                live.trace.record(
                    "claim_check",
                    serde_json::json!({"said": text, "selected": selected}),
                );
                let told = format!(
                    "{FROM_RIG} You said: \"{text}\". You made no tool call in that reply, so \
                     nothing was done. {selected} If the person asked for that action, call the \
                     tool now, then confirm in a few words. If you were only describing something \
                     already done, say nothing."
                );
                send(world, Down::Note(told));
            }
            Up::Save(steps) => {
                let kept = &mut world.resource_mut::<OpenCalls>().0;
                for step in steps {
                    match step.is_open() {
                        true => kept.insert(step.id(), step),
                        false => kept.remove(&step.id()),
                    };
                }
                world.resource_mut::<Unconfirmed>().0 = true;
                world.resource::<Wake>().wake();
            }
            Up::Usage(_) => {}
            Up::Problem(why) => report(world, &why),
            Up::Call {
                id,
                name,
                arguments,
            } => {
                tell_changes(world);
                world.resource_mut::<Live>().owes = false;
                ask(world, id, &name, &arguments);
            }
            // The wish stands, so the next frame opens another, briefed anew.
            Up::Expired => hang_up(world),
            Up::Ended(ended) => {
                hang_up(world);
                // Asked to stop, the wish already says so: a provider change reopens.
                if let Err(why) = ended {
                    refuse(world, &why);
                }
            }
        }
    }
}

/// On a tool call that the live model made: the id its session knows it by.
#[derive(Component, Clone, Copy)]
struct Spoken(u64);

/// Has the kernel do the live model's call `id`, as one of 33: with its gates, its approval
/// and its record of effects.
fn ask(world: &mut World, id: u64, name: &str, arguments: &str) {
    let refuse = |why: &str| {
        let why = why.to_owned();
        Down::NotRun { id, why }
    };
    let Some(me) = orchestrator::find(world) else {
        return send(world, refuse("Agent 33 is gone."));
    };
    let Ok(name) = name.try_into() else {
        return send(world, refuse("There is no such tool."));
    };
    let arguments = serde_json::from_str(arguments).unwrap_or(Value::Null);
    let call = ToolCall::from_wire(format!("voice-{id}"), ToolFunction::new(name, arguments));
    world.spawn((ToolRequest { call }, ForAgent(me), Spoken(id)));
    world.resource::<Wake>().wake();
}

/// A tool of 33 did what a call asked. What it selected needs no telling: its result says it.
pub(crate) fn acted(world: &mut World, call: Entity) {
    if world.get::<Spoken>(call).is_some() {
        let selected = roster::selected(world);
        world.resource_mut::<Live>().announced = selected;
    }
}

/// Tells the live model what came of its call, and keeps it in 33's conversation.
fn tell_result(settled: On<Add<Settled>>, spoken: Query<(), With<Spoken>>, mut commands: Commands) {
    let call = settled.entity;
    if spoken.contains(call) {
        commands.queue(move |world: &mut World| told_result(world, call));
    }
}

fn told_result(world: &mut World, call: Entity) {
    let (Some(&Spoken(id)), Some(request), Some(outcome)) = (
        world.get::<Spoken>(call),
        world.get::<ToolRequest>(call),
        world.get::<Outcome>(call),
    ) else {
        return;
    };
    let result = outcome.tool_result();
    let parts = result.output().as_content().iter();
    let output = parts
        .map(|part| part.to_text(""))
        .collect::<Vec<_>>()
        .join("\n");
    let function = &request.call.function;
    let (name, arguments) = (function.name.to_string(), function.arguments.clone());
    let given = match arguments.is_empty() {
        true => String::new(),
        false => format!(" {}", Value::Object(arguments.clone())),
    };
    let line = tools::head(output.lines().next().unwrap_or_default(), 90);
    let did = tools::head(&format!("{name} → {line}{given}"), 240);
    keep(world, entry(Author::rig().titled("voice"), &did));
    world.resource::<Live>().trace.record(
        "tool",
        serde_json::json!({"id": id, "name": name, "arguments": arguments, "output": output}),
    );
    let ran = world.get::<Started>(call).is_some() && !result.is_refused() && !result.is_skipped();
    send(
        world,
        match ran {
            true => Down::Result { id, output },
            false => Down::NotRun { id, why: output },
        },
    );
    world.resource::<Wake>().wake();
}

/// What a note to the model starts with, so it is not taken for speech.
pub(crate) const FROM_RIG: &str = "[From rig, not spoken by the person]";

/// What the user's own words start with in a note that holds more.
const FROM_USER: &str = "[Typed by the user]";

/// Tells the listening model of a selection that changed other than by its
/// own call, so it knows which agent "this" is.
fn tell_changes(world: &mut World) {
    let current = roster::selected(world);
    let live = world.resource::<Live>();
    if live.phase == Phase::Off || current == live.announced {
        return;
    }
    // After a close, keep_shown picks a surviving root in the next First.
    // Don't announce the gap between despawn and that fallback.
    if current.is_none() && !multiplexer::roots(world).is_empty() {
        return;
    }
    world.resource_mut::<Live>().announced = current;
    let told = format!(
        "{FROM_RIG} {} The person changed the view themselves. Say nothing unless asked.",
        roster::selection(world)
    );
    send(world, Down::Note(told));
}

fn show(
    live: Res<Live>,
    pipeline: Res<Pipeline>,
    wanted: Res<VoiceWanted>,
    mut status: ResMut<AppStatus>,
) {
    let provider = live
        .session
        .as_ref()
        .map_or("", |(provider, _)| provider.name());
    let item = match live.phase {
        Phase::Off if pipeline.is_open() => match pipeline.doing {
            Doing::Nothing => ITEM.says("voice", Tone::Plain),
            Doing::Recording => ITEM.says("● rec", Tone::Red),
            Doing::Transcribing => ITEM.says("transcribing …", Tone::Yellow),
            Doing::Speaking => ITEM.says("speaking", Tone::Green),
        },
        Phase::Off if wanted.open => ITEM.says("mic …", Tone::Yellow),
        Phase::Off => ITEM.says("", Tone::Plain),
        Phase::Connecting => ITEM.says(format!("mic … {provider}"), Tone::Yellow),
        Phase::Listening => ITEM.says(format!("● mic {provider}"), Tone::Red),
    };
    let current = status.0.iter().find(|shown| shown.name == ITEM.name);
    if current.map_or(!item.text.is_empty(), |shown| shown.text != item.text) {
        status.0.show(item);
    }
}

/// How 33 is on a call, after what it is told in any conversation.
const MANNERS: &str = "You are on a call with the user: what you hear is them, and what you say is \
    spoken to them.\n\
    - Speak little: one short sentence. Summarize code and long output, and say paths only if asked. \
    If you did not understand, ask briefly.\n\
    - On a call you have only the tools given here. Give what needs others, such as files, the shell \
    or the web, to a numbered agent. When a list is open on screen, `look` reads it, and \
    `press_keys` and `type_text` choose.\n\
    - Never say an action is happening or done unless its tool call returned in this same turn. If a \
    result's “Selected:” line differs from what you believed, trust it and tell the user.\n\
    - “This agent” is the selected one, as it was when they spoke. Ask if unclear.\n\
    - “Quiet”, “hush”, “never mind”, “hold on” or “wait”: stop talking, no tools. Stop an agent's \
    work only on a clear request like “stop agent two”.\n\
    - Goodbyes, “checking out” and “I'm done” are not requests to quit, close or log out.\n\
    - A message that starts with [From rig, not spoken by the person] is news, never the user's \
    words, answer or consent. Pass it on in one short sentence, but remember a changed selection \
    silently. Never read a missing-tool warning aloud; follow it. If it lists what the person said in \
    order, check the original speech for missed requests, and never repeat a completed action.\n\
    - What is said here is kept in your conversation, with what is typed to you. Its end is below; \
    `read_conversation` with agent 33 has the rest.";

/// What the live model is told: what 33's own model is, then how to speak,
/// `more` from the settings and how things stand.
fn instructions(world: &mut World, me: Entity, more: Option<&str>) -> String {
    let mut sections = world.query::<(&PromptSection, Option<&SectionOf>)>();
    let role = world.get::<SystemPrompt>(me).cloned().unwrap_or_default();
    let own = system_prompt(me, &role, sections.iter(world)).text();
    let briefing = briefing(world, me);
    let parts = [own.as_str(), MANNERS, more.unwrap_or_default(), &briefing];
    let parts = parts.into_iter().filter(|part| !part.is_empty());
    parts.collect::<Vec<_>>().join("\n\n")
}

/// How things stand when the call starts: the agents, the selection and the
/// end of 33's conversation.
fn briefing(world: &mut World, me: Entity) -> String {
    let said = tools::conversation(world, me);
    let from = said.len().saturating_sub(16);
    let latest = said.get(from..).unwrap_or_default().iter();
    let latest: Vec<_> = latest
        .map(|(who, text)| format!("{who}: {}", tools::head(text, 500)))
        .collect();
    format!(
        "Briefing, as of this moment.\n{}\n{}\nThe end of your conversation, oldest first:\n{}",
        roster::roster(world),
        roster::selection(world),
        latest.join("\n")
    )
}

#[cfg(test)]
mod tests;
