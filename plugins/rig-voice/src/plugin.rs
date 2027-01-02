//! The plugin: a call with agent 33. While it is on, a live model speaks and
//! listens as 33, the orchestrator: with its instructions, its tools for
//! directing agents and its conversation. The microphone always goes to 33,
//! and so does what is typed or sent to it. `/voice` and the talk key, which
//! the fox has, open and close the call. With the provider `pipeline` there is no live model: see
//! the `pipeline` module.

use std::path::PathBuf;
use std::sync::Mutex;

use rig_harness::companion::Companion;
use rig_harness::prelude::*;
use rig_harness::rig_core::conversation::unattached;
use rig_harness::rig_ecs::prompt::system_prompt;
use rig_harness::rig_ecs::session_log::ReflectSaved;
use rig_harness::rig_ecs::stage::passed;
use rig_tui::{
    AppStatus, AppStatusPartsExt, FRONT, Side, StatusItem, StatusSystems, Tone, WindowPresence,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::engine::{self, Config, Down, Handle, Provider, Source, Up};
use crate::pipeline::{self, Doing, Pipeline, SttSettings, TtsSettings};
use crate::trace::Trace;
use rig_basics::multiplexer::{self, roster};
use rig_basics::orchestrator::{self, CanTalk, Listening, OrchestratorPlugin, TalkKey, tools};

/// Voice control of rig through a live model: `[voice]` in settings.toml.
#[derive(Default)]
pub struct VoicePlugin;

/// `[voice]` of `RIG_HOME/settings.toml`.
#[derive(
    rig_harness::rig_core::schemars::JsonSchema, Resource, Deserialize, Clone, Debug, Default,
)]
#[schemars(crate = "rig_harness::rig_core::schemars", extend("x-rig-public" = true))]
#[serde(default, deny_unknown_fields)]
pub struct VoiceSettings {
    /// `openai`, `gemini`, `xai` or `pipeline`; `/voice <provider>` changes it for the session.
    #[schemars(extend("enum" = (Provider::ALL.into_iter().map(Provider::name).chain([pipeline::NAME]).collect::<Vec<_>>())))]
    pub provider: Option<String>,
    /// Each provider's live model, in place of its default.
    pub openai_model: Option<String>,
    /// OpenAI audio.input.turn_detection, default semantic VAD.
    #[schemars(extend("x-rig-secret" = true))]
    pub turn_detection: Option<serde_json::Map<String, Value>>,
    /// Live model to use with Gemini.
    pub gemini_model: Option<String>,
    /// Live model to use with xAI.
    pub xai_model: Option<String>,
    /// The provider's voice, by name, in place of its default, which is a
    /// female voice on each provider (marin, Kore, Ara).
    pub voice: Option<String>,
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
    #[schemars(extend("x-rig-secret" = true))]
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
    /// What the key to talk does. `hold`: she listens for as long as it is down, and a short press ends
    /// what goes on. `toggle`: a short press opens the microphone until the next one.
    pub talk: Talk,
    /// The two services of the provider `pipeline`.
    pub stt: SttSettings,
    pub tts: TtsSettings,
}

/// What the key to talk does.
#[derive(
    Deserialize,
    rig_harness::rig_core::schemars::JsonSchema,
    Clone,
    Copy,
    Debug,
    Default,
    PartialEq,
    Eq,
)]
#[schemars(crate = "rig_harness::rig_core::schemars", extend("x-rig-public" = true))]
#[serde(rename_all = "lowercase")]
pub enum Talk {
    #[default]
    Hold,
    Toggle,
}

/// The provider survives a restart. Opening the microphone requires a fresh request.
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

/// What was said in a call while 33 worked on a turn, for its conversation
/// once the turn ends. Saved, so a restart meanwhile loses none of it.
#[derive(Resource, Reflect, Serialize, Deserialize, Clone, Debug, Default)]
#[reflect(opaque, Resource, Saved, Default, Clone, Serialize, Deserialize)]
struct Unwritten(Vec<Entry>);

/// Whom the live model speaks as, from when a call opens. Saved, as what was said in it
/// can be written down after a restart.
#[derive(Resource, Reflect, Clone, Debug, Default)]
#[reflect(Resource, Saved, Default)]
struct CallOf(Option<String>);

/// The agent of the call, or else whom the person talks to here.
fn talks(world: &mut World) -> Option<Entity> {
    let of = world.resource::<CallOf>().0.clone().map(AgentId);
    let mut agents = world.query_filtered::<(Entity, &AgentId), With<Agent>>();
    let of = of.and_then(|of| of.find_in(agents.iter(world)));
    of.or_else(|| {
        let picked = world.resource::<Pipeline>().picked.clone();
        pipeline::near(world, &picked)
    })
}

const ITEM: StatusItem = StatusItem::new("voice", Side::Left, 90, 9);

impl Plugin for VoicePlugin {
    fn build(&self, app: &mut App) {
        app.add_setting::<VoiceSettings>("voice")
            .register_type::<VoiceWanted>()
            .register_type::<VoiceTuning>()
            .register_type::<Unwritten>()
            .register_type::<CallOf>()
            .init_resource::<Companion>();
        rig_harness::load::<OrchestratorPlugin>(app, "rig-basics", "");
    }

    fn finish(&self, app: &mut App) {
        if !app.runs_front(FRONT) {
            return;
        }
        connect(app);
        app.init_resource::<VoiceTuning>()
            .init_resource::<AppStatus>()
            .add_status_part(&ITEM, "Voice: the microphone")
            .add_command(
                "voice",
                "Talk to the agent: alone as a tap of the talk key; on, off or a provider (openai, gemini, xai, pipeline)",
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
                (follow_key, reconcile)
                    .chain()
                    .after(pipeline::turn)
                    .after(tell_changes)
                    .before(rig_tui::ChoiceSystems),
            )
            .add_systems(PostUpdate, show.in_set(StatusSystems::Show));
    }
}

/// What joins a running session to 33, in any front.
fn connect(app: &mut App) {
    app.init_resource::<VoiceWanted>()
        .add_systems(PostStartup, |mut wanted: ResMut<VoiceWanted>| {
            wanted.open = false
        })
        .init_resource::<CanTalk>()
        .init_resource::<Live>()
        .init_resource::<Unwritten>()
        .init_resource::<CallOf>()
        .add_observer(|event: On<WindowPresence>, mut commands: Commands| {
            let presence = *event.event();
            commands.queue(move |world: &mut World| {
                world.insert_resource(presence);
                world.resource_mut::<VoiceWanted>().open = false;
                // A picked agent has its own wish, independent of VoiceWanted.
                world.resource_mut::<Pipeline>().wanted = false;
                if matches!(presence, WindowPresence::Shown(_)) {
                    return;
                }
                world.resource_mut::<Pipeline>().finishing = false;
                pipeline::close(world);
                hang_up(world);
            });
        })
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
            take_over
                .run_if(passed(Stage::Gate))
                .in_set(GateSystems::Fallback)
                .ambiguous_with_all(),
        );
    pipeline::install(app);
}

/// Does what the talk key says. A call stays open when the key goes up.
fn follow_key(
    mut keys: MessageReader<TalkKey>,
    window: Option<Res<WindowPresence>>,
    settings: Res<VoiceSettings>,
    mut wanted: ResMut<VoiceWanted>,
    mut pipeline: ResMut<Pipeline>,
    mut notices: MessageWriter<Notice>,
) {
    for &key in keys.read() {
        let (TalkKey::Down(at) | TalkKey::Up(at)) = key;
        if window.as_deref().is_some_and(|state| match state {
            WindowPresence::Closed => true,
            WindowPresence::Shown(since) => at < *since,
        }) {
            continue;
        }
        if pipeline::chosen(&wanted, &settings, &pipeline.picked) {
            wanted.open |= pipeline.picked.is_33() && matches!(key, TalkKey::Down(_));
            if pipeline.follow(key, settings.talk) {
                notices.write(Notice::info(None, "Voice: hold the key while you speak."));
            }
        } else if matches!(key, TalkKey::Down(_)) {
            wanted.open = !wanted.open;
        }
    }
}

/// `/voice [on|off|openai|gemini|xai|pipeline]`; alone it opens the microphone, or closes it.
fn voice(
    In(args): In<CommandArgs>,
    mut wanted: ResMut<VoiceWanted>,
    mut pipeline: ResMut<Pipeline>,
    settings: Res<VoiceSettings>,
    mut notices: MessageWriter<Notice>,
) {
    let mut open = |wanted: &mut VoiceWanted, open| match pipeline.picked.is_33() {
        true => wanted.open = open,
        false => (pipeline.wanted, pipeline.finishing) = (open, false),
    };
    match args.args.trim() {
        "" => {
            if pipeline::chosen(&wanted, &settings, &pipeline.picked) {
                wanted.open |= pipeline.picked.is_33();
                pipeline.press(false);
            } else {
                wanted.open = !wanted.open;
            }
        }
        "on" => open(&mut wanted, true),
        "off" => {
            wanted.open = false;
            open(&mut wanted, false);
        }
        name => match Provider::named(name)
            .map(Provider::name)
            .or(pipeline::named(name))
        {
            Some(provider) => {
                wanted.provider = Some(provider.to_owned());
                open(&mut wanted, true);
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

/// Opens or closes the session as is [wanted](Pipeline::is_wanted).
fn reconcile(world: &mut World) {
    if matches!(
        world.get_resource::<WindowPresence>(),
        Some(WindowPresence::Closed)
    ) {
        world.resource_mut::<VoiceWanted>().open = false;
        world.resource_mut::<Pipeline>().wanted = false;
        return;
    }
    let wanted = world.resource::<VoiceWanted>().clone();
    let pipeline = world.resource::<Pipeline>();
    let (picked, open) = (pipeline.picked.clone(), pipeline.is_wanted(&wanted));
    let settings = world.resource::<VoiceSettings>().clone();
    let settings = world.resource::<VoiceTuning>().over(settings);
    let piped = pipeline::chosen(&wanted, &settings, &picked);
    if !piped || !open {
        pipeline::close(world);
    }
    let named = wanted.provider.as_deref().or(settings.provider.as_deref());
    let provider = match named {
        // A live model speaks as 33 alone.
        _ if piped => Err(String::new()),
        None => Ok(Provider::OpenAi),
        Some(name) => Provider::named(name).ok_or_else(|| {
            format!("no provider is called `{name}`; use openai, gemini, xai or pipeline")
        }),
    };
    let running = world
        .resource::<Live>()
        .session
        .as_ref()
        .map(|(provider, _)| *provider);
    if running.is_some() && (!open || running != provider.as_ref().ok().copied()) {
        if !picked.is_33() {
            let agent = world.resource::<ShownAgent>().0;
            let why = "Voice: the call is over. Words that you were just saying may not \
                       have reached it.";
            world.write_message(Notice::warn(agent, why));
        }
        hang_up(world);
        return;
    }
    if !open || running.is_some() {
        return;
    }
    if let (Err(why), false) = (&provider, piped) {
        return refuse(world, why);
    }
    let Some(me) = pipeline::near(world, &picked) else {
        return refuse(world, "there is no agent to talk to");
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
            let of = world.get::<AgentId>(me).map(|id| id.0.clone());
            world.resource_mut::<CallOf>().0 = of;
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
    world.resource_mut::<Pipeline>().wanted = false;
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
    if let Some(me) = talks(world) {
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
    let me = talks(world);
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

/// What a live session, which takes text only, is told of `message`: its text
/// and the notes about files not attached. `None` if it is empty, a command or
/// has an attachment.
fn speakable(message: &Incoming) -> Option<String> {
    let parts = message.parts.iter().map(|part| match part {
        MessagePart::Text(text) => Some(text.as_str()),
        MessagePart::Attachment(attachment) => {
            let note = attachment.content.as_text();
            note.filter(|note| unattached(note).is_some())
        }
    });
    let text = parts.collect::<Option<Vec<_>>>()?.join("\n");
    let text = text.trim();
    (message.command().is_none() && !text.is_empty()).then(|| text.to_owned())
}

/// Gives the live model what comes in for 33 while it listens, typed or
/// news, in place of a turn of 33's own model. One that runs finishes first,
/// and takes what comes meanwhile. An attachment still starts a turn: a live
/// session takes text only. What came after one goes with that turn too, so
/// nothing passes it.
fn take_over(world: &mut World) {
    write_down(world);
    if world.resource::<Live>().phase != Phase::Listening {
        return;
    }
    let me = talks(world);
    let Some(me) = me.filter(|me| world.get::<ActiveTurn>(*me).is_none()) else {
        return;
    };
    let mut coming = world.query_filtered::<(
        Entity,
        &Effect,
        &Incoming,
        &ForAgent,
        &Decision,
        Has<Restored>,
    ), (ReadyToStart, IncomingMessages)>();
    let mut coming: Vec<_> = coming
        .iter(world)
        .filter(|(_, _, _, agent, decision, _)| agent.0 == me && !decision.is_decided())
        .collect();
    coming.sort_unstable_by_key(|(_, effect, ..)| effect.id());
    let taken: Vec<_> = coming
        .into_iter()
        .take_while(|(.., restored)| !restored)
        .map_while(|(entity, _, message, ..)| {
            let asks = message.mode != DeliveryMode::Inform;
            Some((entity, message.author.clone(), speakable(message)?, asks))
        })
        .collect();
    // Told as one: each note is answered, and what comes with a message, such
    // as the window it was written in, is no message of its own.
    let several = taken.len() > 1;
    let answer = taken.iter().any(|(.., asks)| *asks);
    let mut told = Vec::new();
    for (message, author, text, _) in taken {
        if let Some(mut decision) = world.get_mut::<Decision>(message) {
            decision.decide(Decider::plugin("rig-voice"), Resolution::custom("spoken"));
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
            Up::Usage(_) => {}
            Up::Problem(why) => report(world, &why),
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
                world.resource_mut::<Live>().owes = false;
                let began = std::time::Instant::now();
                let output = match talks(world) {
                    Some(me) => orchestrator::call(world, me, &name, &arguments),
                    None => "The agent of this call is gone.".to_owned(),
                };
                // Results say what is selected.
                let selected = roster::selected(world);
                world.resource_mut::<Live>().announced = selected;
                let line = tools::head(output.lines().next().unwrap_or_default(), 90);
                let did = tools::head(&format!("{name} → {line}{given}"), 240);
                keep(world, entry(Author::rig().titled("voice"), &did));
                let took = u64::try_from(began.elapsed().as_micros()).unwrap_or(u64::MAX);
                world.resource::<Live>().trace.record(
                    "tool",
                    serde_json::json!({"id": id, "name": name, "arguments": arguments, "output": output, "took_us": took}),
                );
                send(world, Down::Result { id, output });
                world.resource::<Wake>().wake();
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
    mut listening: ResMut<Listening>,
    wake: Res<Wake>,
) {
    let call = (live.phase == Phase::Listening).then(Companion::default);
    let recording = pipeline.hears.clone();
    if listening.set_if_neq(Listening(call.or(recording))) {
        // The fox shows it in the next frame.
        wake.wake();
    }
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
        Phase::Off if pipeline.is_wanted(&wanted) => ITEM.says("mic …", Tone::Yellow),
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
    `read_conversation` with your own number has the rest.";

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
