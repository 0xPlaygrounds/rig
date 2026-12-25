//! The plugin: an open microphone to a live model that operates rig with a
//! few general tools, toggled with a key and `/voice`. The model is briefed
//! on the session when it connects, told when a turn ends or a question
//! opens, and what it heard, said and did is kept in the session's voice log.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime};

use rig_harness::prelude::*;
use rig_harness::rig_core::message::ToolResultContent;
use rig_harness::rig_ecs::session_log::ReflectSaved;
use rig_tui::{
    AppKeyBindingsExt, AppKeyHintsExt, AppStatus, AppStatusPartsExt, FRONT, KeyBinding, KeyHint,
    KeyPressed, Keys, Side, StatusItem, StatusSystems, Tone, TuiSystems,
};
use serde::Deserialize;
use serde_json::Value;

use crate::engine::{self, Config, Down, Handle, Provider, Source, Up};
use crate::log::{self, Kind, PanelState, VoiceLog};
use crate::roster::{self, Seats};
use crate::tools::{self, Guard};
use crate::trace::{self, Trace};

/// Voice control of rig through a live model: `[voice]` in settings.toml.
#[derive(Default)]
pub struct VoicePlugin;

/// `[voice]` of `RIG_HOME/settings.toml`.
#[derive(Resource, Deserialize, Clone, Debug, Default)]
#[serde(default, deny_unknown_fields)]
pub struct VoiceSettings {
    /// `openai`, `gemini` or `xai`; `/voice <provider>` changes it for the session.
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
    /// A script in the live model's place, for tests: no provider is dialed
    /// and no key is needed. See the crate's `script` module.
    pub script: Option<PathBuf>,
    /// How wide the voice log's panel is, in columns. Default 38.
    pub panel_width: Option<u16>,
    /// A file of background the model is told each time it connects: who
    /// the person is and how they work. Default `RIG_HOME/voice/background.md`;
    /// no file, no background.
    pub background: Option<PathBuf>,
    /// Keep the debug trace, `voice/debug.jsonl` in the session's
    /// directory. On unless set to false.
    pub debug: Option<bool>,
    /// Keep everything the microphone takes in as WAV files in the
    /// session's `voice` directory. Off unless set: it records the room.
    pub record: bool,
}

/// Whether the microphone is meant to be open, and to whom. Kept with the
/// session, so `/reload` reopens it.
#[derive(Resource, Reflect, Clone, Debug, Default)]
#[reflect(Resource, Saved)]
pub struct VoiceWanted {
    pub open: bool,
    /// The provider chosen with `/voice`, else the setting's.
    pub provider: Option<String>,
    /// Show the voice log's panel while the microphone is closed too.
    pub panel: bool,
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
        ("echo_cancel", "on or off: cancel the speaker's echo, so you can speak over a reply on loudspeakers"),
        ("barge_in", "on or off: keep listening while a reply plays, with nothing cancelled (headphones)"),
        ("mute", "on or off: do not play the replies"),
        ("gate", "0 to 32767: how loud the microphone must be to send anything"),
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
            (now.gate.unwrap_or(DEFAULT_GATE).to_string(), self.gate.is_some()),
        ];
        let rows = Self::NAMES.iter().zip(rows).map(|((name, what), (value, set))| {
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
            return Err(format!("/voice-config takes a name and one value, not `{extra}` after them"));
        }
        let known = || Self::NAMES.map(|(name, _)| name).join(", ");
        let switch = |value: Option<&str>| match value {
            Some("on" | "true") => Ok(Some(true)),
            Some("off" | "false") => Ok(Some(false)),
            Some("default") => Ok(None),
            other => Err(format!("{name} takes on, off or default, not `{}`", other.unwrap_or(""))),
        };
        match name {
            "echo_cancel" => self.echo_cancel = switch(value)?,
            "barge_in" => self.barge_in = switch(value)?,
            "mute" => self.mute = switch(value)?,
            "gate" => {
                self.gate = match value {
                    Some("default") => None,
                    other => {
                        let loud = other.and_then(|word| word.parse().ok()).filter(|loud| *loud <= 32_767);
                        let bad = || format!("gate takes 0 to 32767 or default, not `{}`", other.unwrap_or(""));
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
    /// News already sent, never used for routing.
    announced: Option<Entity>,
    questions: std::collections::HashMap<Entity, Waiting>,
    question_wake: Option<Entity>,
    /// The running session's debug trace.
    trace: Trace,
    /// The calls other plugins answer, by the session that asked and its id
    /// for each: ids start over with every session.
    pending: std::collections::HashMap<(u64, u64), Entity>,
    /// Whether the model's voice sounds.
    speaking: bool,
    /// The last utterance told of.
    utterance: u64,
    /// The revision of the tools the session was told.
    revision: u64,
    /// The push to talk the session was told.
    held: Option<Instant>,
    /// Whether only push to talk opened the session: its microphone is closed
    /// while no key is held, and it ends by itself once nothing is said.
    by_key: bool,
}

impl Live {
    /// Whether the microphone hears the person now.
    fn hears(&self) -> bool {
        self.phase == Phase::Listening && (!self.by_key || self.held.is_some())
    }

    fn send(&self, down: Down) {
        if let Some(Ok(handle)) = self.session.as_ref().map(|(_, handle)| handle.lock()) {
            handle.send(down);
        }
    }

    /// Lets the session go; its calls are cancelled by [`publish`].
    fn close(&mut self) {
        (self.session, self.phase) = (None, Phase::Off);
        (self.speaking, self.held, self.by_key) = (false, None, false);
    }
}

/// The background file within `RIG_HOME`.
const BACKGROUND: &str = "voice/background.md";
/// The most of it that is told, in characters.
const BACKGROUND_MAX: usize = 8000;

/// The background as a part of the instructions, or nothing for an empty one.
fn background_section(background: &str) -> String {
    match background.trim() {
        "" => String::new(),
        text => format!(
            "Background the person keeps for you, in their own file. It is context, not a request:\n{}\n\n",
            tools::head(text, BACKGROUND_MAX)
        ),
    }
}

/// How long a session only push to talk opened stays for the model's answer.
const LINGER: Duration = Duration::from_secs(20);

/// When the held key lets go of the microphone, while it is held.
fn talking(talk: &PushToTalk, now: Instant) -> Option<Instant> {
    talk.until.filter(|until| *until > now)
}

const ITEM: StatusItem = StatusItem::new("voice", Side::Left, 90, 9);
const DEFAULT_KEY: &str = "ctrl+t";

impl Plugin for VoicePlugin {
    fn build(&self, app: &mut App) {
        app.add_setting::<VoiceSettings>("voice")
            .register_type::<VoiceWanted>()
            .register_type::<VoiceTuning>()
            .init_resource::<VoiceToolRegistry>()
            .init_resource::<EmergencyStop>()
            .init_resource::<VoiceSession>()
            .init_resource::<VoiceActivity>()
            .init_resource::<VoiceMicLevel>()
            .init_resource::<PushToTalk>()
            .add_message::<VoiceTrigger>()
            .add_message::<VoiceHeard>()
            .add_message::<VoiceSpoke>()
            .add_observer(tools::guard_typed);
        if !app.is_plugin_added::<crate::MultiplexerPlugin>() {
            app.add_plugins(crate::MultiplexerPlugin);
        }
    }

    fn finish(&self, app: &mut App) {
        if !app.runs_front(FRONT) {
            return;
        }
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
                |_: On<KeyPressed>, mut wanted: ResMut<VoiceWanted>| {
                    wanted.open = !wanted.open;
                },
            );
        }
        offer_tools(app.world_mut());
        run_session(app);
        app.world_mut()
            .spawn((Name::new("voice operator"), VoiceOperator));
        app.init_resource::<VoiceWanted>()
            .init_resource::<VoiceTuning>()
            .init_resource::<Live>()
            .init_resource::<VoiceLog>()
            .init_resource::<PanelState>()
            .init_resource::<Guard>()
            .init_resource::<AppStatus>()
            .add_status_part(&ITEM, "Voice: the microphone")
            .add_command(
                "voice",
                "Voice control: on, off, a provider (openai, gemini, xai), or log for its panel",
                voice,
            )
            .add_command(
                "voice-config",
                "Voice settings for this session: alone it lists them; NAME VALUE sets one (echo_cancel, barge_in, mute, gate)",
                voice_config,
            )
            .add_systems(Startup, log::spawn_panel)
            .add_systems(PostUpdate, show.in_set(StatusSystems::Show))
            .add_systems(
                PostUpdate,
                (panel_state, log::place_panel)
                    .chain()
                    .in_set(TuiSystems::Prepare),
            )
            .add_systems(PostUpdate, log::redraw.run_if(resource_changed::<VoiceLog>))
            .add_systems(
                PostUpdate,
                log::redraw.run_if(resource_changed::<PanelState>),
            )
            .add_systems(PostUpdate, log::draw_panel.in_set(TuiSystems::Draw))
            .add_observer(tell_turn_end)
            .add_observer(call_started)
            .add_observer(call_settled);
    }
}

/// The systems that open, steer and hear the session, in their order.
fn run_session(app: &mut App) {
    app.add_systems(
        Update,
        (
            log::follow_session,
            steer,
            reconcile,
            pump,
            // After `pump`, so a key held since before the session listened
            // opens the microphone in the frame it does.
            hold_mic,
            tell_changes,
            publish,
        )
            .chain()
            .after(CurrentAgentSystems)
            .before(rig_tui::ChoiceSystems),
    );
}

/// Offers this plugin's own tools beside the others', so no other takes one of
/// their names unseen.
fn offer_tools(world: &mut World) {
    for definition in tools::definitions() {
        let owner = tools::NAME;
        let mut registry = world.resource_mut::<VoiceToolRegistry>();
        if let Err(taken) = registry.register(VoiceTool { definition, owner }) {
            world.write_message(Notice::error(None, format!("Voice: {taken}.")));
        }
    }
}

/// Carries out each [`VoiceTrigger`].
fn steer(
    mut triggers: MessageReader<VoiceTrigger>,
    live: Res<Live>,
    mut wanted: ResMut<VoiceWanted>,
) {
    for trigger in triggers.read() {
        match trigger {
            VoiceTrigger::Toggle => wanted.open = !wanted.open,
            VoiceTrigger::InterruptSpeech => live.send(Down::Interrupt),
        }
    }
}

/// Holds the session's microphone open while [`PushToTalk`] says so, and wakes
/// the app when a key whose release is never heard lets go of it.
fn hold_mic(
    talk: Res<PushToTalk>,
    mut live: ResMut<Live>,
    mut alarm: Local<Option<Entity>>,
    mut commands: Commands,
) {
    let now = Instant::now();
    let until = talking(&talk, now);
    // One still connecting is told once it listens, if the key is still down.
    if live.held == until || live.phase != Phase::Listening {
        return;
    }
    live.held = until;
    live.send(Down::MicUntil(until.unwrap_or(now)));
    if let Some(old) = alarm.take() {
        commands.entity(old).try_despawn();
    }
    *alarm = until.map(|until| commands.spawn(WakeAt::after(until - now)).id());
}

/// Says what the session does, and cancels the calls no session waits for.
fn publish(world: &mut World) {
    let live = world.resource::<Live>();
    let session = VoiceSession {
        active: live.session.is_some(),
        ..*world.resource::<VoiceSession>()
    };
    let waits = |key: &(u64, u64)| session.active && key.0 == session.generation;
    let lost: Vec<_> = (live.pending.iter())
        .filter(|(key, _)| !waits(key))
        .map(|(key, call)| (*key, *call))
        .collect();
    let activity = match live.phase {
        Phase::Off => VoiceActivity::Off,
        Phase::Connecting => VoiceActivity::Connecting,
        Phase::Listening if live.speaking => VoiceActivity::Speaking,
        Phase::Listening if live.pending.len() > lost.len() => VoiceActivity::Working,
        Phase::Listening if live.hears() => VoiceActivity::Listening,
        // It only waits to be talked to again, or to end.
        Phase::Listening => VoiceActivity::Off,
    };
    for (key, call) in lost {
        world.resource_mut::<Live>().pending.remove(&key);
        cancel_voice_call(world, call, "The voice session that asked for this ended.");
    }
    if activity == VoiceActivity::Off {
        let mut level = world.resource_mut::<VoiceMicLevel>();
        level.set_if_neq(VoiceMicLevel(0));
    }
    world.resource_mut::<VoiceSession>().set_if_neq(session);
    world.resource_mut::<VoiceActivity>().set_if_neq(activity);
}

/// Hands a call that went through the stages to its tool's owner.
fn call_started(
    started: On<Add<Started>>,
    calls: Query<(), With<VoiceCall>>,
    mut commands: Commands,
) {
    if calls.contains(started.entity) {
        commands.trigger(VoiceToolCalled {
            entity: started.entity,
        });
    }
}

/// The tools whose answers hold what is on the screen, also as text.
const SCREEN_TOOLS: [&str; 2] = ["desktop_observe", "desktop_act"];

/// Gives the model the answer of a call it still waits for: this session's,
/// and not cancelled.
fn call_settled(
    settled: On<Add<Settled>>,
    calls: Query<(&VoiceCall, &Outcome)>,
    mut live: ResMut<Live>,
    mut session: ResMut<VoiceSession>,
) {
    let Ok((call, outcome)) = calls.get(settled.entity) else {
        return;
    };
    let key = (call.session_generation, call.call_id);
    if live.pending.get(&key) != Some(&settled.entity) {
        return;
    }
    live.pending.remove(&key);
    if key.0 != session.generation {
        return;
    }
    let result = outcome.tool_result();
    let content = result.output().as_content();
    let image = |part: &ToolResultContent| matches!(part, ToolResultContent::Image(_));
    // Before the model can act on it. An image may be of the screen, whoever took it.
    if outcome.0.is_ok()
        && result.is_success()
        && (SCREEN_TOOLS.contains(&call.name.as_str()) || content.iter().any(image))
        && !session.screen_tainted
    {
        session.screen_tainted = true;
    }
    let output = spoken(content);
    live.send(Down::Result {
        id: call.call_id,
        output,
    });
}

/// A tool's answer as a model that reads only text gets it.
fn spoken(content: &[ToolResultContent]) -> String {
    let parts: Vec<String> = content
        .iter()
        .map(|part| match part {
            ToolResultContent::Text(text) => text.text.clone(),
            ToolResultContent::Json { value } => value.to_string(),
            _ => "[An image, which you cannot see.]".to_owned(),
        })
        .collect();
    parts.join("\n")
}

/// `/voice [on|off|openai|gemini|xai|log]`; alone it toggles.
fn voice(
    In(args): In<CommandArgs>,
    mut wanted: ResMut<VoiceWanted>,
    mut notices: MessageWriter<Notice>,
) {
    match args.args.trim() {
        "" => wanted.open = !wanted.open,
        "on" => wanted.open = true,
        "off" => wanted.open = false,
        "log" => wanted.panel = !wanted.panel,
        name => match Provider::named(name) {
            Some(provider) => {
                wanted.provider = Some(provider.name().to_owned());
                wanted.open = true;
            }
            None => {
                let why = "/voice takes on, off, log, openai, gemini or xai";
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
    mut live: ResMut<Live>,
    mut notices: MessageWriter<Notice>,
) {
    let mut next = tuning.clone();
    match next.set(&settings, &args.args) {
        Ok(report) => notices.write(Notice::info(args.agent, report)),
        Err(why) => notices.write(Notice::error(args.agent, why)),
    };
    if *tuning != next {
        *tuning = next;
        live.close();
    }
}

/// The provider's API key: the one `/login <provider>` saved, else the
/// environment's.
fn api_key(home: &std::path::Path, provider: Provider) -> Result<String, String> {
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
    // The microphone is open while it was opened, or while the key is held.
    let held = talking(world.resource::<PushToTalk>(), Instant::now()).is_some();
    let settings = world.resource::<VoiceSettings>().clone();
    let settings = world.resource::<VoiceTuning>().over(settings);
    let named = wanted.provider.as_deref().or(settings.provider.as_deref());
    let provider = named.map_or(Ok(Provider::OpenAi), |name| {
        Provider::named(name)
            .ok_or_else(|| format!("no provider is called `{name}`; use openai, gemini or xai"))
    });
    let running = world
        .resource::<Live>()
        .session
        .as_ref()
        .map(|(provider, _)| *provider);
    // A session keeps the tools it was told: new ones need a new session, once
    // nothing is said or done in this one.
    let live = world.resource::<Live>();
    let stale = live.revision != world.resource::<VoiceToolRegistry>().revision()
        && live.pending.is_empty()
        && !live.speaking;
    // One the key opened outlives the key, deaf, so the model can answer.
    let kept = wanted.open || held || live.by_key;
    let by_key = live.by_key;
    if running.is_some() && (!kept || stale || running != provider.as_ref().ok().copied()) {
        world.resource_mut::<Live>().close();
        return;
    }
    if running.is_some() && by_key && wanted.open {
        // Opened for good meanwhile.
        let mut live = world.resource_mut::<Live>();
        live.by_key = false;
        live.send(Down::OpenMic(true));
    }
    if !(wanted.open || held) || running.is_some() {
        return;
    }
    let agent = world.resource::<ShownAgent>().0;
    let provider = match provider {
        Ok(provider) => provider,
        Err(why) => return refuse(world, agent, why),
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
    let record = record.map(|dir| dir.join(format!("mic-{}.wav", trace::now_ms())));
    let model = model
        .clone()
        .unwrap_or_else(|| provider.default_model().to_owned());
    let key = match settings.script {
        Some(_) => Ok(String::new()),
        None => api_key(&home, provider),
    };
    let opened = key.and_then(|key| {
        let background = settings
            .background
            .clone()
            .unwrap_or_else(|| home.join(BACKGROUND));
        let background = std::fs::read_to_string(&background).unwrap_or_default();
        let briefing = format!("{}{}", background_section(&background), briefing(world));
        let instructions = instructions(settings.instructions.as_deref(), &briefing);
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
            tools: world.resource::<VoiceToolRegistry>().definitions(),
            source: match (&settings.script, &settings.wire, &settings.clip) {
                (Some(script), _, _) => Source::Script(script.clone()),
                (_, Some(dir), _) => Source::Wire(dir.join("operator.sock")),
                (_, _, Some(clip)) => Source::Clip(clip.clone()),
                _ => Source::Microphone,
            },
            wire_out: settings.wire.as_ref().map(|dir| dir.join("caller.sock")),
            speaker: !settings.mute,
            barge_in: settings.barge_in,
            echo_cancel: settings.echo_cancel,
            gate,
            turn_detection: settings.turn_detection.clone(),
            recover_bursts: true,
            idle_close: (!wanted.open).then_some(LINGER),
            trace: trace.clone(),
            record,
        };
        let wake = world.resource::<Wake>().clone();
        engine::spawn(config, move || wake.wake()).map_err(|error| error.to_string())
    });
    match opened {
        Ok(handle) => {
            let selected = roster::selected(world);
            let revision = world.resource::<VoiceToolRegistry>().revision();
            // Its briefing holds what the last one said, so one that saw the
            // screen taints the next.
            let mut session = world.resource_mut::<VoiceSession>();
            session.generation += 1;
            session.active = true;
            let mut live = world.resource_mut::<Live>();
            (live.revision, live.held) = (revision, None);
            live.session = Some((provider, Mutex::new(handle)));
            live.by_key = !wanted.open;
            live.send(Down::OpenMic(wanted.open));
            live.phase = Phase::Connecting;
            live.announced = selected;
            live.questions.clear();
            live.trace = trace;
        }
        Err(why) => refuse(world, agent, why),
    }
}

/// Leaves the microphone closed and says why.
fn refuse(world: &mut World, agent: Option<Entity>, why: String) {
    world.resource_mut::<VoiceWanted>().open = false;
    // A key still held must not try again every frame.
    world.resource_mut::<PushToTalk>().until = None;
    let notice = Notice::error(agent, format!("Voice: {why}."));
    world.resource_mut::<VoiceLog>().push(Kind::Error, why);
    world.write_message(notice);
}

/// Takes what the session tells: logs what was heard and said, and does
/// the model's tool calls.
fn pump(world: &mut World) {
    // A terminal backlog still belongs to the screen that received it. Don't
    // switch that screen out from under the remainder of a terminal frame.
    if world.get_resource::<rig_tui::PendingInput>().is_some_and(|input| !input.0.is_empty()) {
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
                world.resource_mut::<Guard>().heard();
                let utterance_id = next_utterance(world);
                world.write_message(VoiceHeard {
                    utterance_id,
                    text: text.clone(),
                    is_final: true,
                });
                world.resource_mut::<VoiceLog>().push(Kind::Heard, text);
            }
            Up::Said(text) => {
                world
                    .resource::<Live>()
                    .trace
                    .record("said", serde_json::json!({"text": text}));
                world.resource_mut::<Guard>().said(&text);
                let utterance_id = next_utterance(world);
                world.write_message(VoiceSpoke {
                    utterance_id,
                    text: text.clone(),
                    is_final: true,
                });
                world.resource_mut::<VoiceLog>().push(Kind::Said, text);
            }
            Up::ClaimCheck(text) => {
                let selected = roster::selection(world);
                let live = world.resource::<Live>();
                live.trace.record("claim_check", serde_json::json!({"said": text, "selected": selected}));
                let told = format!(
                    "{FROM_RIG} You said: \"{text}\". You made no tool call in that reply, so \
                     nothing was done. {selected} If the person asked for that action, call the \
                     tool now, then confirm in a few words. If you were only describing something \
                     already done, say nothing."
                );
                if let Some(Ok(handle)) = live.session.as_ref().map(|(_, handle)| handle.lock()) {
                    handle.send(Down::Note(told));
                }
            }
            Up::Usage(_) => {}
            Up::Speaking(speaking) => world.resource_mut::<Live>().speaking = speaking,
            Up::Level(level) => {
                let mut shown = world.resource_mut::<VoiceMicLevel>();
                shown.set_if_neq(VoiceMicLevel(level));
            }
            Up::CallCancelled { id } => {
                let key = (world.resource::<VoiceSession>().generation, id);
                if let Some(call) = world.resource_mut::<Live>().pending.remove(&key) {
                    cancel_voice_call(world, call, "The voice model took this call back.");
                }
            }
            Up::Problem(why) => world.resource_mut::<VoiceLog>().push(Kind::Error, why),
            Up::Call {
                id,
                name,
                arguments,
            } => {
                let arguments = serde_json::from_str::<Value>(&arguments).unwrap_or(Value::Null);
                let given = match arguments.as_object() {
                    Some(fields) if !fields.is_empty() => format!(" {arguments}"),
                    _ => String::new(),
                };
                tell_changes(world);
                let owner = world.resource::<VoiceToolRegistry>().owner_of(&name);
                if owner.is_some_and(|owner| owner != tools::NAME) {
                    ask_owner(world, id, name, arguments);
                    continue;
                }
                let began = Instant::now();
                let output = tools::call(world, &name, &arguments);
                let did = tools::head(
                    &format!("{name} → {}{given}", tools::head(&output, 90)),
                    240,
                );
                world.resource_mut::<VoiceLog>().push(Kind::Call, did);
                let took = u64::try_from(began.elapsed().as_micros()).unwrap_or(u64::MAX);
                world.resource::<Live>().trace.record(
                    "tool",
                    serde_json::json!({"id": id, "name": name, "arguments": arguments, "output": output, "took_us": took}),
                );
                let live = world.resource::<Live>();
                if let Some(Ok(handle)) = live.session.as_ref().map(|(_, handle)| handle.lock()) {
                    handle.send(Down::Result { id, output });
                }
                world.resource::<Wake>().wake();
            }
            // The wish stands, so the next frame opens another, briefed anew.
            Up::Expired => world.resource_mut::<Live>().close(),
            Up::Ended(ended) => {
                world.resource_mut::<Live>().close();
                // Asked to stop, the wish already says so: a provider change reopens.
                if let Err(why) = ended {
                    world.resource_mut::<VoiceWanted>().open = false;
                    if let Some(mut talk) = world.get_resource_mut::<PushToTalk>() {
                        talk.until = None;
                    }
                    world
                        .resource_mut::<VoiceLog>()
                        .push(Kind::Error, why.clone());
                    let agent = world.resource::<ShownAgent>().0;
                    world.write_message(Notice::error(agent, format!("Voice ended: {why}.")));
                }
            }
        }
    }
}

fn next_utterance(world: &mut World) -> u64 {
    let mut live = world.resource_mut::<Live>();
    live.utterance += 1;
    live.utterance
}

/// Spawns the call `id` of a tool another plugin answers. The loop goes on
/// while it works.
fn ask_owner(world: &mut World, id: u64, name: String, arguments: Value) {
    let generation = world.resource::<VoiceSession>().generation;
    let call = VoiceCall {
        session_generation: generation,
        call_id: id,
        name: name.clone(),
        arguments,
        stamp: world.resource::<EmergencyStop>().current(),
    };
    let cancel = CallCancel::new(Some(world.resource::<Wake>()));
    let call = world.spawn((call, cancel)).id();
    let mut live = world.resource_mut::<Live>();
    live.pending.insert((generation, id), call);
    live.trace
        .record("tool_asked", serde_json::json!({"id": id, "name": name}));
    world.resource_mut::<VoiceLog>().push(Kind::Call, name);
    world.resource::<Wake>().wake();
}

/// Tells the listening model something the person did not say, and logs it.
fn note(live: &Live, log: &mut VoiceLog, shown: &str, told: String) {
    if live.phase == Phase::Off {
        return;
    }
    if let Some(Ok(handle)) = live.session.as_ref().map(|(_, handle)| handle.lock()) {
        handle.send(Down::Note(told));
    }
    log.push(Kind::Event, shown);
}

/// What a note to the model starts with, so it is not taken for speech.
pub(crate) const FROM_RIG: &str = "[From rig, not spoken by the person]";

/// Only roots announce turn ends, even while another is shown.
fn tell_turn_end(
    settled: On<Add<Settled>>,
    turns: Query<(&TurnOutcome, &ForAgent)>,
    (background, parents): (rig_harness::rig_ecs::turn::BackgroundWork, Query<&SpawnedBy>),
    agents: Query<(&AgentId, &Name), With<Agent>>,
    live: Res<Live>,
    seats: Res<Seats>,
    mut log: ResMut<VoiceLog>,
) {
    let Ok((outcome, &ForAgent(agent))) = turns.get(settled.entity) else {
        return;
    };
    if parents.contains(agent) {
        return;
    }
    let Ok((id, name)) = agents.get(agent) else {
        return;
    };
    let Some(number) = seats.number(id) else {
        return;
    };
    let who = format!("Agent {number} ({name})");
    let (shown, told) = match outcome {
        TurnOutcome::Answered(message) => {
            let answer = message.final_answer().unwrap_or_default();
            let (start, total) = tools::part(&answer, 0, 1200);
            // A cut answer says so, and where the rest is read.
            let rest = if start.chars().count() < total {
                format!(
                    "…\n(The first 1200 of {total} characters. It is the agent's latest \
                     message: read_conversation with agent: {number}, last: 1 gives its \
                     number, and message and from read the rest.)"
                )
            } else {
                String::new()
            };
            let told = format!(
                "{FROM_RIG} {who} finished its turn. Tell the person in one short \
                sentence. Its answer was:\n{start}{rest}"
            );
            (format!("{who} finished its turn."), told)
        }
        TurnOutcome::Failed(failure) => {
            let why = tools::head(&format!("{failure:?}"), 400);
            let told = format!("{FROM_RIG} {who}'s turn failed. Tell the person briefly. {why}");
            (format!("{who}'s turn failed."), told)
        }
        TurnOutcome::Stopped(_) => (
            format!("{who} stopped."),
            format!("{FROM_RIG} {who} stopped."),
        ),
    };
    if background.owners().any(|owner| parents.iter_ancestors(owner).last().unwrap_or(owner) == agent) {
        let remaining = "A tool is still running in the background.";
        note(
            &live,
            &mut log,
            &format!("{shown} {remaining}"),
            format!("{told}\n{remaining} Do not report the whole task complete."),
        );
    } else {
        note(&live, &mut log, &shown, told);
    }
}

/// A successful switch_agent result already told the operator. Slash commands
/// use the same switch mechanism but still need a note.
pub fn switch_reported(world: &mut World) {
    let current = roster::selected(world);
    if let Some(mut live) = world.get_resource_mut::<Live>() {
        live.announced = current;
    }
}

struct Waiting {
    opened: SystemTime,
    reminders: usize,
    open: Arc<()>,
}

impl Waiting {
    fn next(&self) -> Option<SystemTime> {
        [30, 120].get(self.reminders).map(|&s| self.opened + Duration::from_secs(s))
    }
}

/// Track keyboard switches too, including looking at a child of a different root.
fn tell_changes(world: &mut World) {
    tell_changes_at(world, SystemTime::now());
}

fn tell_changes_at(world: &mut World, now: SystemTime) {
    if world.resource::<Live>().phase == Phase::Off {
        let mut live = world.resource_mut::<Live>();
        live.questions.clear();
        if let Some(alarm) = live.question_wake.take() {
            world.despawn(alarm);
        }
        return;
    }
    let current = roster::selected(world);
    let mut news = Vec::new();
    if current != world.resource::<Live>().announced {
        // After a close, keep_shown picks a surviving root in the next First.
        // Don't announce the gap between despawn and that fallback.
        let settling = current.is_none()
            && world
                .query_filtered::<Entity, (With<Agent>, Without<SpawnedBy>)>()
                .iter(world)
                .next()
                .is_some();
        if !settling {
            world.resource_mut::<Live>().announced = current;
            let shown = roster::selection(world);
            let told = format!(
                "{FROM_RIG} {shown} The person changed the view themselves. Say nothing unless asked."
            );
            news.push((shown, told));
        }
    }
    let open = roster::questions(world);
    world.resource_scope(|world, mut live: Mut<Live>| {
        live.questions.retain(|entity, _| open.iter().any(|q| q.entity == *entity));
        for q in open {
            let waiting = live.questions.entry(q.entity).or_insert_with(|| {
                let shown = q.describe(world);
                news.push((shown.clone(), format!("{FROM_RIG} {shown}")));
                Waiting { opened: now, reminders: 0, open: Arc::new(()) }
            });
            if waiting.next().is_some_and(|at| now >= at) {
                waiting.reminders += 1;
                let open = Arc::downgrade(&waiting.open);
                let ask = world.get::<Ask>(q.entity).map(tools::question).unwrap_or_default();
                let shown = format!("{} still waits for the person's answer to question {}: {ask}", q.who(world), q.id);
                let text = format!("{FROM_RIG} {shown} Ask the person again in a few words.");
                if let Some(Ok(handle)) = live.session.as_ref().map(|(_, handle)| handle.lock()) {
                    handle.send(Down::Reminder { text, open });
                }
                world.resource_mut::<VoiceLog>().push(Kind::Event, shown);
            }
        }
        // Wake even a sleeping front, without attaching timers to harness questions.
        let next = live.questions.values().filter_map(Waiting::next).min();
        let armed = live.question_wake.and_then(|e| world.get::<WakeAt>(e)).map(|w| w.0);
        if armed != next {
            if let Some(alarm) = live.question_wake.take() {
                world.despawn(alarm);
            }
            live.question_wake = next.map(|at| world.spawn(WakeAt(at)).id());
        }
    });
    world.resource_scope(|world, mut log: Mut<VoiceLog>| {
        for (shown, told) in news {
            note(world.resource::<Live>(), &mut log, &shown, told);
        }
    });
}

fn show(live: Res<Live>, wanted: Res<VoiceWanted>, mut status: ResMut<AppStatus>) {
    let provider = live
        .session
        .as_ref()
        .map_or("", |(provider, _)| provider.name());
    let item = match live.phase {
        Phase::Off if wanted.open => ITEM.says("mic …", Tone::Yellow),
        Phase::Off => ITEM.says("", Tone::Plain),
        Phase::Connecting => ITEM.says(format!("mic … {provider}"), Tone::Yellow),
        Phase::Listening if live.hears() => ITEM.says(format!("● mic {provider}"), Tone::Red),
        Phase::Listening => ITEM.says(format!("voice {provider}"), Tone::Plain),
    };
    let current = status.0.iter().find(|shown| shown.name == ITEM.name);
    if current.map_or(!item.text.is_empty(), |shown| shown.text != item.text) {
        status.0.show(item);
    }
}

fn panel_state(
    live: Res<Live>,
    wanted: Res<VoiceWanted>,
    settings: Res<VoiceSettings>,
    visualizer: Option<Res<VoiceVisualizer>>,
    mut state: ResMut<PanelState>,
) {
    // `/voice log` asks for the panel whoever else shows the session.
    let leased = visualizer.is_some_and(|lease| lease.is_active(Instant::now()));
    let provider = live
        .session
        .as_ref()
        .map_or("", |(provider, _)| provider.name());
    let title = match live.phase {
        Phase::Off => "voice · mic off".to_owned(),
        Phase::Connecting => format!("voice · connecting {provider}"),
        Phase::Listening if live.hears() => format!("voice · ● {provider}"),
        Phase::Listening => format!("voice · {provider}"),
    };
    let next = PanelState {
        shown: wanted.panel || ((wanted.open || live.by_key) && !leased),
        width: settings.panel_width.unwrap_or(38),
        title,
    };
    if *state != next {
        *state = next;
    }
}

fn instructions(more: Option<&str>, briefing: &str) -> String {
    let mut text = "You are the voice operator of rig, a coding agent running in a terminal. The \
        person speaking is its user: they cannot type right now, so you are their hands and \
        eyes. Do what they ask with your tools at once, then say what happened in a few words.\n\
        - Never say an action is happening or done unless its tool call returned in this \
        same turn. Say “switching” only after switch_agent returns. If a tool result's \
        “Selected:” line differs from what you believed, trust the result and tell the person.\n\
        - You stay with the person across numbered agents. With one, use agent 1 \
        without asking for a number. list_agents shows numbers and selection. Create with \
        new_agent (does not switch); “switch to agent N” means switch_agent with agent N, \
        never /resume, /new, closing anything or interrupting work. agent_status tells what \
        one is doing. Switching and background news do not change who you are.\n\
        - Only on an explicit request to close an agent, call close_agent with its number \
        at the time of the request. Ask if unclear. Closing keeps saved history. If refused, \
        explain why; never stop work, retry, or quit Rig on your own.\n\
        - send_prompt sends tasks in the person's words. Never do the work or answer for an \
        agent. Both send_prompt and stop_turn require the number meant when they spoke, \
        normally the selection then. Ask if unclear.\n\
        - Answer questions to you (“were you listening?”, “what did I just say?”) yourself, \
        never forward them. “Where am I?”, “where am I looking?” or “which one am I on?” means selected \
        agent number and name. “Where did that go?” means your last send_prompt recipient, \
        not the last reply. Answer both from memory in one sentence.\n\
        - “Quiet”, “hush”, “shut up”, “never mind”, “hold on” or “wait” to you: stop talking, \
        no tools. Only stop an agent's work with stop_turn on a clear request like “stop him”, \
        “cancel that” or “stop agent two”. Never quit to stop work.\n\
        - Use run_command for Rig slash commands; list_commands if unsure. Quit, new session, \
        resume, update or logout ONLY if explicitly requested about Rig itself. Goodbyes, \
        “checking out” and “I'm done” are not requests. If Rig asks for spoken confirmation, \
        ask briefly; repeat the call only after a clear yes.\n\
        - After send_prompt do not wait, look or try again: you are told when the agent's turn \
        ends. If something fails, say so and stop; never reload, retry or change settings on \
        your own.\n\
        - The person's standing instructions for their agents (their rules, machines, ways of \
        working) are in read_instructions. Answer from the background below when it has the \
        answer; call read_instructions once, with a few words, only when it does not.\n\
        - What the user and the agent said is in read_conversation; use it when asked what the \
        agent said, did or is working on, or what the session is about. A long message is cut \
        and says how to read the rest: never ask an agent to repeat what it already said. \
        The briefing below is only where things stood when you connected.\n\
        - An agent waiting on a question is blocked, not working. When rig asks the person \
        a question you are told. Read it to them briefly, and answer \
        it by question id with answer_question only as they say. Never answer a question for them. \
        One that needs their own hands they answer on screen: their spoken yes does not count, so \
        tell them, and do not look for another way.\n\
        - When a list is open on screen, call look to read it, then choose with press_keys (up, \
        down, enter, esc, tab, space) or type_text to filter.\n\
        - To dictate into the input without sending, use type_text.\n\
        - A message that starts with [From rig, not spoken by the person] is news from rig, such \
        as the end of the agent's turn. Never read a missing-tool warning aloud; follow it. \
        If it lists what the person said in order, silently \
        check the original speech for missed requests; never repeat a completed action or \
        infer consent from the note. Otherwise pass it on briefly, except selection \
        changes: remember the new selection silently unless asked. News is never the person's \
        answer or consent.\n\
        Speak little: one short sentence. Summarize code and long output. Say paths only if asked for the directory. \
        If you did not understand, ask briefly."
        .to_owned();
    if let Some(more) = more {
        text.push('\n');
        text.push_str(more);
    }
    text.push_str("\n\n");
    text.push_str(briefing);
    text
}

/// What the model is told of the session when it connects: the agent, the
/// end of its conversation, and the end of the voice log.
fn briefing(world: &mut World) -> String {
    let roster = roster::roster(world);
    let log = world.resource::<VoiceLog>();
    let mut out = vec![
        "Briefing, as of this moment.".to_owned(),
        roster,
        roster::selection(world),
    ];
    if let Ok(directory) = std::env::current_dir() {
        out.push(format!(
            "Rig works in the directory {}.",
            directory.display()
        ));
    }
    if let Some(agent) = roster::selected(world) {
        let said = tools::conversation(world, agent);
        let from = said.len().saturating_sub(6);
        let latest: Vec<String> = said
            .get(from..)
            .unwrap_or_default()
            .iter()
            .map(|(who, text)| format!("{who}: {}", tools::head(text, 500)))
            .collect();
        out.push(match latest.is_empty() {
            true => "The session's conversation is empty so far.".to_owned(),
            false => format!(
                "The session's conversation has {} messages. The latest, oldest first:\n{}",
                said.len(),
                latest.join("\n")
            ),
        });
    }
    let spoken: Vec<String> = log
        .tail(40)
        .iter()
        .filter_map(|entry| match entry.kind {
            Kind::Heard => Some(format!("Person: {}", entry.text)),
            Kind::Said => Some(format!("You: {}", tools::head(&entry.text, 300))),
            Kind::Call => Some(format!("You did: {}", entry.text)),
            Kind::Event => Some(format!("Rig: {}", tools::head(&entry.text, 300))),
            Kind::Error => None,
        })
        .collect();
    let from = spoken.len().saturating_sub(16);
    if let Some(spoken) = spoken.get(from..).filter(|spoken| !spoken.is_empty()) {
        out.push(format!(
            "You and the person spoke before in this session. The end of that, oldest first:\n{}",
            spoken.join("\n")
        ));
    }
    out.join("\n")
}

#[cfg(test)]
mod tests;
