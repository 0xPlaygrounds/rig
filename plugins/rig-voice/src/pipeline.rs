//! Talking to 33 with no live model, as the provider `pipeline`: what is
//! recorded between two presses of the voice key is transcribed and sent to
//! 33 as the user's message, 33's own model answers it in a normal turn, and
//! the answer is spoken a sentence at a time as it streams.
//!
//! The devices and both services are worked on one thread of their own, which
//! runs while voice is on ([`Down`] in, [`Up`] out). A device is open only
//! while it records or plays.

use std::borrow::Borrow;
use std::collections::VecDeque;
use std::future::pending;
use std::path::Path;
use std::sync::{Arc, Mutex, mpsc};
use std::time::Instant;

use futures::channel::mpsc::{UnboundedReceiver, UnboundedSender, unbounded};
use futures::future::{AbortHandle, Abortable, LocalBoxFuture};
use futures::stream::FuturesOrdered;
use futures::{FutureExt, StreamExt};
use rig_harness::companion::{Companion, Reply, Words, add_near};
use rig_harness::prelude::*;
use rig_harness::rig_core::Model;
use rig_harness::rig_core::audio_generation::{AudioEncoding, AudioGenerationRequest};
use rig_harness::rig_core::http_client::{DynHttpClient, Uri};
use rig_harness::rig_core::providers::openai::wire::{Auth, Speech, Transcriptions};
use rig_harness::rig_core::providers::openai::{GPT_4O_MINI_TTS, OpenAI, OpenAIConfig};
use rig_harness::rig_core::streaming::Item;
use rig_harness::rig_core::transcription::TranscriptionRequest;
use serde::Deserialize;

use crate::audio::{self, Device, LowPass};
use crate::engine::Provider;
use crate::plugin::Talk;
use crate::plugin::{VoiceSettings, VoiceWanted, api_key, report};
use crate::sentence::is_heard;
use crate::sentences::sentences;
use rig_basics::orchestrator::{Spoken, TalkKey};

/// Its name among the providers.
pub(crate) const NAME: &str = "pipeline";
/// OpenAI's model that hears, unless another is named.
const TRANSCRIBER: &str = "gpt-4o-transcribe";
/// The sentences said of a reply that is not spoken: more than it has.
const SILENT: usize = usize::MAX;

/// `[voice.stt]`: the speech-to-text service.
#[derive(rig_harness::rig_core::schemars::JsonSchema, Deserialize, Clone, Debug, Default)]
#[schemars(crate = "rig_harness::rig_core::schemars", extend("x-rig-public" = true))]
#[serde(default, deny_unknown_fields)]
pub struct SttSettings {
    /// Where its OpenAI audio endpoints are, such as
    /// `http://localhost:8000/v1`. OpenAI when left out.
    #[schemars(extend("x-rig-secret" = true))]
    pub base_url: Option<String>,
    /// Default `gpt-4o-transcribe`; needed with another server.
    pub model: Option<String>,
    /// The environment variable that holds its key. OpenAI's key is the
    /// saved one when left out, and another server is sent none.
    pub key_env: Option<String>,
}

/// `[voice.tts]`: the text-to-speech service.
#[derive(rig_harness::rig_core::schemars::JsonSchema, Deserialize, Clone, Debug, Default)]
#[schemars(crate = "rig_harness::rig_core::schemars", extend("x-rig-public" = true))]
#[serde(default, deny_unknown_fields)]
pub struct TtsSettings {
    /// As [`SttSettings::base_url`].
    #[schemars(extend("x-rig-secret" = true))]
    pub base_url: Option<String>,
    /// Default `gpt-4o-mini-tts`; needed with another server.
    pub model: Option<String>,
    /// Default `marin`; needed with another server.
    pub voice: Option<String>,
    /// How fast it speaks. Default 1, and 1.35 is brisk.
    pub speed: Option<f32>,
    /// As [`SttSettings::key_env`].
    pub key_env: Option<String>,
}

/// The rate of what is uploaded, and of the raw audio the endpoint answers.
const RATE: u32 = 24_000;
/// 10 ms at [`RATE`], in bytes: whole samples at the rates speakers have.
const BLOCK: usize = 480;
/// How long the key is down, at least, for that to be no mere press.
pub(crate) const HOLD: Duration = Duration::from_millis(300);
/// After this long without a sound nobody holds the key any more, whatever it says: its release can be
/// lost, as when the screen is locked.
pub(crate) const LOST: Duration = Duration::from_secs(20);
/// How often the microphone is read and the speaker asked if it is done.
const POLL: Duration = Duration::from_millis(50);
/// What the speaker's own buffer may still hold once its queue is empty.
const TAIL: Duration = Duration::from_millis(200);
/// How long a service may send nothing.
const PATIENCE: Duration = Duration::from_secs(60);
/// The most that is recorded at once, in seconds: under the 25 MB OpenAI takes.
const LONGEST: usize = 300;

const MANNERS: &str = "Voice is on: the user may speak to you, and your answers are read aloud. \
    Answer briefly, in plain sentences, with what matters first. Code blocks, tables and links are \
    not read. What they said was transcribed, so a word may be misheard.";

pub mod call;
mod lane;

/// The [`NAME`] when `name` is it.
pub(crate) fn named(name: &str) -> Option<&'static str> {
    name.eq_ignore_ascii_case(NAME).then_some(NAME)
}

/// Whether this is the provider to use. It always is for an agent the person
/// picked.
pub(crate) fn chosen(
    wanted: &VoiceWanted,
    settings: &VoiceSettings,
    companion: &Companion,
) -> bool {
    let provider = wanted.provider.as_deref().or(settings.provider.as_deref());
    !companion.is_33() || provider.and_then(named).is_some()
}

/// What the thread is at.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Doing {
    #[default]
    Nothing,
    Recording,
    Transcribing,
    Speaking,
}

enum Down {
    /// The number of this recording, and whom the person speaks to in it.
    /// It is held if a key is down for it.
    Record(u32, Companion, bool),
    Transcribe,
    /// Forgets what was recorded.
    Drop,
    Say(String),
    Hush,
}

enum Up {
    /// And while it records, whom the recording is for.
    Doing(Doing, Option<Companion>),
    /// What was said in a recording, or why that is not known, and to whom.
    Heard(Companion, Result<String, String>),
    /// The microphone does not record, in the recording of this number.
    Deaf(u32, String),
    /// The recording of this number is over by itself, and what was said comes as ever.
    Lost(u32),
    Problem(String),
}

/// How the devices are opened; a test has its own.
#[derive(Resource, Clone)]
pub(crate) struct Devices {
    pub(crate) microphone: Arc<dyn Fn() -> Result<Device, String> + Send + Sync>,
    pub(crate) speaker: Arc<dyn Fn() -> Result<Device, String> + Send + Sync>,
}

impl Default for Devices {
    fn default() -> Self {
        Self {
            microphone: Arc::new(audio::prepare_microphone),
            speaker: Arc::new(audio::speaker),
        }
    }
}

/// The running pipeline, if voice is on with it. Its thread ends with `line`.
#[derive(Resource, Default)]
pub(crate) struct Pipeline {
    line: Option<Line>,
    pub(crate) doing: Doing,
    /// Whether the key was last pressed to record.
    recording: bool,
    /// When it went down for that, until it is up.
    since: Option<Instant>,
    /// Whether there was something to end as it went down: a recording, or speech.
    ends: bool,
    /// Whether it records without a key that is held.
    opened: bool,
    /// How often it was, which tells a late failure from one of now.
    records: u32,
    mute: bool,
    /// Whether the user's last message to 33 was spoken.
    aloud: bool,
    /// Who is picked, as of the last [`turn`]. All of the voice goes by this, so that
    /// a change takes effect there alone, whatever made it and whenever in a frame. A
    /// recording has its own, from when it began.
    pub(crate) picked: Companion,
    /// Whether this is to be open for a picked agent, from a press of the key on. It
    /// ends as they go back to 33, whose own wish is [`VoiceWanted::open`].
    pub(crate) wanted: bool,
    /// Whom the recording that runs is for.
    pub(crate) hears: Option<Companion>,
    /// The recordings of which it is not known yet what came. Each ends in one
    /// [`Up::Heard`] or [`Up::Deaf`].
    open: usize,
    /// The person turned away, and this closes once none of them is open, also if they
    /// go on to another agent. Not any more once they record again.
    pub(crate) finishing: bool,
    /// 33's model call that streams, or the words a picked agent answers, the
    /// text so far and the sentences said.
    reply: Option<(Entity, String, usize)>,
}

struct Line {
    interrupt: AbortHandle,
    recording: Arc<Mutex<Option<u32>>>,
    down: UnboundedSender<Down>,
    up: Mutex<mpsc::Receiver<Up>>,
    /// What 33 is told while voice is on.
    section: Entity,
}

impl Drop for Line {
    fn drop(&mut self) {
        self.interrupt.abort();
        *self.recording.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }
}

impl Pipeline {
    pub(crate) fn is_open(&self) -> bool {
        self.line.is_some()
    }

    /// Whether the voice is to be open for whom the person talks to.
    pub(crate) fn is_wanted(&self, wanted: &VoiceWanted) -> bool {
        match self.picked.is_33() {
            true => wanted.open,
            false => self.wanted,
        }
    }

    /// Follows the key as its setting has it. Held, it records until it is up. A short press ends what
    /// goes on, and with [`Talk::Toggle`] it opens the microphone until the next. Whether the person is
    /// to be told that they have to hold it.
    pub(crate) fn follow(&mut self, key: TalkKey, talk: Talk) -> bool {
        if talk == Talk::Hold {
            return self.follow_held(key);
        }
        match key {
            TalkKey::Down(at) => {
                self.press(false);
                self.since = self.recording.then_some(at);
            }
            TalkKey::Up(at) => {
                let held = self.since.take().map(|since| at.duration_since(since));
                if self.recording && held.is_some_and(|held| held >= HOLD) {
                    self.press(false);
                }
            }
        }
        false
    }

    fn follow_held(&mut self, key: TalkKey) -> bool {
        match key {
            TalkKey::Down(at) => {
                let speaks = self.reply.is_some() || self.doing == Doing::Speaking;
                let recorded = self.recording;
                self.ends = recorded || speaks;
                if !recorded {
                    self.press(true);
                }
                self.since = Some(at);
                false
            }
            TalkKey::Up(at) => {
                let Some(since) = self.since.take().filter(|_| self.recording) else {
                    return false;
                };
                let was_open = self.ends && self.opened;
                if was_open || at.duration_since(since) >= HOLD {
                    self.press(false);
                    return false;
                }
                self.recording = false;
                self.send(Down::Drop);
                !self.ends
            }
        }
    }

    /// Starts to record, or ends it and sends what was said.
    /// While it is `held` only a sound keeps it open.
    pub(crate) fn press(&mut self, held: bool) {
        self.recording = !self.recording;
        self.opened = self.recording && !held;
        if self.recording {
            (self.finishing, self.wanted) = (false, true);
            self.hush();
            self.records += 1;
            self.open += 1;
            self.send(Down::Record(self.records, self.picked.clone(), held));
        } else {
            self.send(Down::Transcribe);
        }
    }

    #[cfg(test)]
    pub(crate) fn records_now(&self) -> bool {
        self.recording
    }

    #[cfg(test)]
    pub(crate) fn ended(&self) -> bool {
        self.open == 0
    }

    fn hush(&mut self) {
        if let Some((.., said)) = &mut self.reply {
            *said = SILENT;
        }
        self.send(Down::Hush);
    }

    fn send(&self, down: Down) {
        if let Some(line) = &self.line {
            match &down {
                Down::Record(number, ..) => {
                    *line.recording.lock().unwrap_or_else(|e| e.into_inner()) = Some(*number)
                }
                Down::Transcribe | Down::Drop => {
                    *line.recording.lock().unwrap_or_else(|e| e.into_inner()) = None
                }
                _ => {}
            }
            let _ = line.down.unbounded_send(down);
        }
    }
}

pub(crate) fn install(app: &mut App) {
    add_near(app);
    app.init_resource::<Pipeline>()
        .init_resource::<Devices>()
        .add_observer(on_delivered)
        .add_observer(on_stop)
        .add_observer(on_retry)
        .add_systems(
            Update,
            (
                pump.before(AgentLoop),
                // Once the page and the commands had their say.
                turn.after(AgentLoop).before(CurrentAgentSystems),
            ),
        )
        .add_systems(PostUpdate, (read_aloud, read_partner).chain());
}

/// Opens the pipeline to 33, `me`, unless it is open.
///
/// # Errors
/// Names the setting that cannot be used.
pub(crate) fn open(world: &mut World, me: Entity, settings: &VoiceSettings) -> Result<(), String> {
    if world.resource::<Pipeline>().is_open() {
        return Ok(());
    }
    let http = world.get_resource::<Models>();
    let http = http.and_then(|models| models.0.transport().shared());
    let http = http.ok_or("this build of rig has no HTTP client")?;
    let home = world.resource::<RigHome>().0.root();
    let (stt, tts) = (&settings.stt, &settings.tts);
    let hears = Service::new("voice.stt", &stt.base_url, &stt.key_env, home, &http)?;
    let speaks = Service::new("voice.tts", &tts.base_url, &tts.key_env, home, &http)?;
    let voice = Provider::OpenAi.default_voice();
    let (up, ups) = mpsc::channel();
    let wake = world.resource::<Wake>().clone();
    let recording = Arc::new(Mutex::new(None));
    let worker = Worker {
        wanted: recording.clone(),
        stt: hears
            .client
            .transcription(hears.or("model", &stt.model, TRANSCRIBER)?),
        tts: speaks
            .client
            .audio_generation(speaks.or("model", &tts.model, GPT_4O_MINI_TTS)?),
        voice: Manner {
            voice: speaks.or("voice", &tts.voice, voice)?,
            speed: tts.speed.unwrap_or(1.0),
            own: !speaks.openai,
        },
        hears: hears.named("speech to text"),
        speaks: speaks.named("text to speech"),
        devices: world.resource::<Devices>().clone(),
        tell: Box::new(move |event| {
            let _ = up.send(event);
            wake.wake();
        }),
    };
    let runtime = rig_http::runtime::handle().map_err(|error| error.to_string())?;
    let (down, downs) = unbounded();
    let (interrupt, stop) = AbortHandle::new_pair();
    std::thread::Builder::new()
        .name("rig-voice".to_owned())
        .spawn(move || {
            let _ = runtime.block_on(Abortable::new(worker.run(downs), stop));
        })
        .map_err(|error| error.to_string())?;
    let section = PromptSection::new(PromptSection::ORDER_ENVIRONMENT, "voice", MANNERS);
    let section = world.spawn((section, SectionOf(me))).id();
    let mut pipeline = world.resource_mut::<Pipeline>();
    pipeline.mute = settings.mute;
    pipeline.line = Some(Line {
        interrupt,
        recording,
        down,
        up: Mutex::new(ups),
        section,
    });
    // The key that turned voice on also starts to record.
    if pipeline.recording {
        let held = !pipeline.opened;
        pipeline.send(Down::Record(
            pipeline.records,
            pipeline.picked.clone(),
            held,
        ));
    }
    Ok(())
}

/// Closes it: what is recorded, transcribed or said is dropped. It waits while
/// the last words to a picked agent are [finished](turn).
pub(crate) fn close(world: &mut World) {
    let pipeline = world.resource::<Pipeline>();
    let finishes = pipeline.finishing && pipeline.open > 0;
    if finishes || !pipeline.is_open() && !pipeline.recording {
        return;
    }
    let mut pipeline = world.resource_mut::<Pipeline>();
    let (aloud, picked) = (pipeline.aloud, std::mem::take(&mut pipeline.picked));
    let wanted = pipeline.wanted;
    let closed = std::mem::replace(
        &mut *pipeline,
        Pipeline {
            aloud,
            picked,
            wanted,
            ..Pipeline::default()
        },
    );
    if let Some(line) = closed.line {
        world.despawn(line.section);
    }
}

/// One of the two services, as its table of the settings says.
struct Service {
    table: &'static str,
    client: OpenAI,
    openai: bool,
}

impl Service {
    fn new(
        table: &'static str,
        base_url: &Option<String>,
        key_env: &Option<String>,
        home: &Path,
        http: &DynHttpClient,
    ) -> Result<Self, String> {
        let mut config = OpenAIConfig::new("");
        if let Some(url) = base_url {
            config = config.with_base_url(url);
        }
        let url = &config.base_url;
        let uri = url.parse::<Uri>().ok();
        let host = uri.as_ref().and_then(Uri::host).unwrap_or_default();
        let scheme = uri.as_ref().and_then(Uri::scheme_str);
        if host.is_empty() || !matches!(scheme, Some("http" | "https")) {
            return Err(format!(
                "{table}.base_url: `{url}` is no http:// or https:// address"
            ));
        }
        let port = uri.as_ref().and_then(Uri::port_u16).unwrap_or(443);
        let openai =
            scheme == Some("https") && port == 443 && host.eq_ignore_ascii_case("api.openai.com");
        // The user's OpenAI key goes to OpenAI alone.
        let key = match key_env {
            Some(name) => {
                std::env::var(name).map_err(|_| format!("{table}.key_env: {name} is not set"))?
            }
            None if openai => api_key(home, Provider::OpenAi)?,
            None => String::new(),
        };
        config.api_key = key.into();
        config.auth = Auth::OptionalBearer;
        let client = config.connect(http.clone());
        Ok(Self {
            table,
            client,
            openai,
        })
    }

    /// `what` it does, and where, for a failure.
    fn named(&self, what: &str) -> String {
        format!(
            "{what} ([{}] at {})",
            self.table,
            self.client.config().base_url
        )
    }

    /// The setting `name`, or OpenAI's `default` with OpenAI.
    fn or(&self, name: &str, set: &Option<String>, default: &str) -> Result<String, String> {
        let default = self.openai.then(|| default.to_owned());
        set.clone().or(default).ok_or_else(|| {
            let (table, url) = (self.table, &self.client.config().base_url);
            format!("{table}.{name} is not set: name one that {url} has")
        })
    }
}

/// Takes what the thread tells.
fn pump(world: &mut World) {
    let pipeline = world.resource::<Pipeline>();
    let Some(line) = &pipeline.line else {
        return;
    };
    let ups: Vec<Up> = line
        .up
        .lock()
        .map(|up| up.try_iter().collect())
        .unwrap_or_default();
    for up in ups {
        match up {
            Up::Doing(doing, hears) => {
                let mut pipeline = world.resource_mut::<Pipeline>();
                (pipeline.doing, pipeline.hears) = (doing, hears);
            }
            Up::Heard(to, heard) => {
                let mut pipeline = world.resource_mut::<Pipeline>();
                pipeline.open = pipeline.open.saturating_sub(1);
                hear(world, to, heard);
            }
            Up::Deaf(number, why) => {
                let mut pipeline = world.resource_mut::<Pipeline>();
                pipeline.open = pipeline.open.saturating_sub(1);
                pipeline.recording &= pipeline.records != number;
                report(world, &why);
            }
            Up::Lost(number) => {
                let mut pipeline = world.resource_mut::<Pipeline>();
                if pipeline.records == number {
                    (pipeline.recording, pipeline.since) = (false, None);
                }
                let why = format!(
                    "nothing was heard for {} s, so the microphone is closed",
                    LOST.as_secs()
                );
                report(world, &why);
            }
            Up::Problem(why) => report(world, &why),
        }
    }
}

/// Turns to the agent the person picked, before the voice follows the key and opens
/// or closes. What is said stops, and what is being heard is still for the agent
/// before.
pub(crate) fn turn(
    companion: Res<Companion>,
    settings: Option<Res<VoiceSettings>>,
    spoken: Query<Entity, (With<Incoming>, With<Spoken>)>,
    mut wanted: ResMut<VoiceWanted>,
    mut pipeline: ResMut<Pipeline>,
    mut commands: Commands,
) {
    if pipeline.picked.is_still(&companion) {
        // Who is near can be known only now.
        if pipeline.picked != *companion {
            pipeline.picked = companion.clone();
        }
        return;
    }
    // What 33 has not begun with is answered without the voice.
    for message in &spoken {
        commands.entity(message).try_remove::<Spoken>();
    }
    pipeline.hush();
    (pipeline.aloud, pipeline.reply) = (false, None);
    pipeline.picked = companion.clone();
    // What is open stays so for the next one, with the microphone closed.
    pipeline.wanted = pipeline.is_open() && !pipeline.finishing;
    let live = |settings: Res<VoiceSettings>| !chosen(&wanted, &settings, &Companion::default());
    if settings.is_some_and(live) {
        // 33 has a live call, which would listen from here on. It ends as the person
        // leaves, and once they are back it waits for the key.
        wanted.open = false;
        if companion.is_33() && pipeline.recording {
            pipeline.press(false);
        }
    }
    // What was said so far still goes to the agent before.
    pipeline.finishing = pipeline.is_open() && !pipeline.is_wanted(&wanted);
}

/// Sends what was `heard`, as the user's own message, to whom they spoke.
fn hear(world: &mut World, to: Companion, heard: Result<String, String>) {
    let text = match &heard {
        Ok(text) => text.trim(),
        // Dropped: a short press says nothing.
        Err(why) if why.is_empty() => return,
        Err(why) => {
            let to = to.partner();
            let to = to.map(|to| format!("what you said to {}: ", to.name));
            return report(world, &format!("{}{why}", to.unwrap_or_default()));
        }
    };
    if text.is_empty() {
        let agent = world.resource::<ShownAgent>().0;
        world.write_message(Notice::info(agent, "Voice: heard nothing."));
    } else if let Some(words) = to.words(text) {
        world.spawn((words, Spoken));
    } else if let Some(me) = near(world, &to) {
        // Not a slash command, whatever was heard.
        let mut message = Incoming::new(text, DeliveryMode::Steer);
        message.literal = true;
        let aloud = world.resource::<Pipeline>().picked.is_still(&to);
        let message = world.spawn((message, ForAgent(me))).id();
        // Not if they turned away since they said it.
        if aloud {
            world.entity_mut(message).insert(Spoken);
        }
    }
}

/// The agent of this session that `to` is, where nobody of another is picked.
pub(crate) fn near(world: &mut World, to: &Companion) -> Option<Entity> {
    let mut agents = world.query_filtered::<(Entity, &AgentId), With<Agent>>();
    to.near(agents.iter(world))
}

/// 33's answers are spoken from a message the user spoke to one they typed.
fn on_delivered(
    delivered: On<Add<DeliveredIn>>,
    messages: Query<(&Incoming, &ForAgent, Has<Spoken>)>,
    agents: Query<(Entity, &AgentId), With<Agent>>,
    mut pipeline: ResMut<Pipeline>,
) {
    if let Ok((message, to, spoken)) = messages.get(delivered.entity)
        && message.author.kind == AuthorKind::User
        && pipeline.picked.near(agents) == Some(to.0)
    {
        pipeline.aloud = spoken;
    }
}

/// Stopping 33 stops the speech, which may outlast its turn.
fn on_stop(
    stop: On<StopTurn>,
    agents: Query<(Entity, &AgentId), With<Agent>>,
    mut pipeline: ResMut<Pipeline>,
) {
    if pipeline.picked.near(agents) == Some(stop.event_target()) {
        pipeline.hush();
    }
}

/// A reply that failed is made anew: what of it was not said is dropped.
fn on_retry(retried: On<Add<SupersededBy>>, mut pipeline: ResMut<Pipeline>) {
    let failed = |(call, ..): &mut (Entity, String, usize)| *call == retried.entity;
    pipeline.reply.take_if(failed);
}

/// Has each sentence of 33's replies said once it is whole. Whether a reply
/// is spoken is settled as it begins. Read from the deltas: a reply that ends
/// has no `Partial` left.
fn read_aloud(
    mut deltas: MessageReader<StreamDelta>,
    calls: Query<(&ForAgent, Has<Settled>), (With<TurnCall>, Without<SupersededBy>)>,
    agents: Query<(Entity, &AgentId), With<Agent>>,
    mut pipeline: ResMut<Pipeline>,
) {
    if !pipeline.picked.is_33() {
        return deltas.clear();
    }
    let near = pipeline.picked.near(agents);
    for StreamDelta { effect, event, .. } in deltas.read() {
        let ours = calls.get(*effect).is_ok_and(|(of, _)| near == Some(of.0));
        if !ours || !pipeline.is_open() {
            continue;
        }
        let other = |(call, ..): &(Entity, String, usize)| call != effect;
        if pipeline.reply.as_ref().is_some_and(other) {
            say(&mut pipeline, true);
        }
        let speak = pipeline.aloud && !pipeline.mute && !pipeline.recording;
        let said = if speak { 0 } else { SILENT };
        let (_, text, _) = pipeline
            .reply
            .get_or_insert_with(|| (*effect, String::new(), said));
        match event {
            StreamEvent::Start {
                kind: PartKind::Text,
                ..
            } => text.push('\n'),
            StreamEvent::Text { text: more, .. } => text.push_str(more),
            _ => {}
        }
    }
    let Some((call, ..)) = &pipeline.reply else {
        return;
    };
    let done = calls.get(*call).map_or(true, |(_, settled)| settled);
    say(&mut pipeline, done);
}

/// The same with the answer of a picked agent to what the person said.
fn read_partner(
    replies: Query<(Entity, &Words, &Reply), (Changed<Reply>, With<Spoken>)>,
    shown: Res<ShownAgent>,
    mut pipeline: ResMut<Pipeline>,
    mut notices: MessageWriter<Notice>,
) {
    for (entity, words, reply) in &replies {
        let (text, done) = match reply {
            Reply::Saying(text) => (text, false),
            Reply::Said(text) => (text, true),
            Reply::Failed(why) => {
                let why = format!("Voice: {}: {why}.", words.to.name);
                notices.write(Notice::error(shown.0, why));
                continue;
            }
            Reply::Waiting | Reply::Delayed(_) => continue,
        };
        if !pipeline.is_open() || !pipeline.picked.has_begun(words) {
            continue;
        }
        let said = match pipeline.reply.take() {
            Some((of, _, said)) if of == entity => said,
            _ if pipeline.mute || pipeline.recording => SILENT,
            _ => 0,
        };
        pipeline.reply = Some((entity, text.clone(), said));
        say(&mut pipeline, done);
    }
}

/// Has the sentences of the reply said that were not yet.
fn say(pipeline: &mut Pipeline, done: bool) {
    let Some((call, text, said)) = pipeline.reply.take() else {
        return;
    };
    let whole = sentences(&text, done);
    let count = said.max(whole.len());
    for sentence in whole.into_iter().skip(said) {
        pipeline.send(Down::Say(sentence));
    }
    pipeline.reply = (!done).then_some((call, text, count));
}

struct Worker {
    wanted: Arc<Mutex<Option<u32>>>,
    stt: Model<Transcriptions>,
    tts: Model<Speech>,
    voice: Manner,
    /// The two services, for a failure.
    hears: String,
    speaks: String,
    devices: Devices,
    tell: Box<dyn Fn(Up) + Send>,
}

struct Recording {
    number: u32,
    to: Companion,
    /// Closed once [`LONGEST`] is recorded.
    microphone: Option<Device>,
    low_pass: LowPass,
    samples: Vec<i16>,
    rate: u32,
    /// When there was last a sound in it, if a key is held for it.
    sound: Option<Instant>,
}

impl Recording {
    /// Takes what the microphone holds.
    fn take(&mut self) -> Result<(), String> {
        if let Some(microphone) = &self.microphone {
            let taken = microphone.take(usize::MAX)?;
            let taken = self.low_pass.pass(&taken);
            if self.sound.is_some() && is_heard(&taken) {
                self.sound = Some(Instant::now());
            }
            self.samples.extend(taken);
        }
        Ok(())
    }
}

impl Worker {
    /// What is said in a recording that is over.
    fn hears(&self, mut recording: Recording) -> LocalBoxFuture<'static, Up> {
        // What it took before a failure is still sent.
        let _ = recording.take();
        let samples = audio::resample(&recording.samples, recording.rate, RATE);
        let to = recording.to;
        if samples.is_empty() {
            return std::future::ready(Up::Heard(to, Ok(String::new()))).boxed_local();
        }
        let text = transcribe(&self.stt, &self.hears, &samples, RATE);
        text.map(move |text| Up::Heard(to, text)).boxed_local()
    }

    /// Works until the other side is dropped.
    async fn run(self, mut downs: UnboundedReceiver<Down>) {
        let mut recording = None::<Recording>;
        let mut heard = FuturesOrdered::<LocalBoxFuture<'static, Up>>::new();
        // The speech that sounds, and where its next sentences go.
        let mut speech = None::<(
            UnboundedSender<String>,
            LocalBoxFuture<'static, Result<(), String>>,
        )>;
        // After a failure nothing is said until the next recording.
        let mut failed = false;
        let mut told = Doing::Nothing;
        loop {
            let doing = match (&recording, heard.is_empty(), &speech) {
                (Some(_), ..) => Doing::Recording,
                (_, false, _) => Doing::Transcribing,
                (.., Some(_)) => Doing::Speaking,
                _ => Doing::Nothing,
            };
            if std::mem::replace(&mut told, doing) != doing {
                let hears = recording.as_ref().map(|it| it.to.clone());
                (self.tell)(Up::Doing(doing, hears));
            }
            let sounding = async {
                match &mut speech {
                    Some((_, speech)) => speech.await,
                    None => pending().await,
                }
            };
            tokio::select! {
                down = downs.next() => match down {
                    None => return,
                    Some(Down::Record(number, to, held)) => {
                        (speech, failed) = (None, false);
                        if *self.wanted.lock().unwrap_or_else(|e| e.into_inner()) != Some(number) {
                            (self.tell)(Up::Heard(to, Ok(String::new())));
                            continue;
                        }
                        // A key release, a new recording or voice off can overtake device discovery.
                        let microphone = (self.devices.microphone)();
                        let wanted = self.wanted.lock().unwrap_or_else(|e| e.into_inner());
                        if *wanted != Some(number) {
                            (self.tell)(Up::Heard(to, Ok(String::new())));
                            continue;
                        }
                        let started = microphone.and_then(|mic| mic.start().map(|()| mic));
                        drop(wanted);
                        match started {
                            Ok(microphone) => recording = Some(Recording {
                                number,
                                to,
                                rate: microphone.rate,
                                low_pass: LowPass::new(microphone.rate, RATE),
                                microphone: Some(microphone),
                                samples: Vec::new(),
                                sound: held.then(Instant::now),
                            }),
                            Err(why) => (self.tell)(Up::Deaf(number, format!("cannot record: {why}"))),
                        }
                    }
                    Some(Down::Transcribe) => if let Some(recording) = recording.take() {
                        heard.push_back(self.hears(recording));
                    },
                    Some(Down::Drop) => if let Some(recording) = recording.take() {
                        (self.tell)(Up::Heard(recording.to, Err(String::new())));
                    },
                    Some(Down::Say(text)) => if !failed {
                        let (say, _) = speech.get_or_insert_with(|| {
                            let (say, texts) = unbounded();
                            let (tts, voice) = (self.tts.clone(), self.voice.clone());
                            let (speaks, open) = (self.speaks.clone(), self.devices.speaker.clone());
                            (say, speak(tts, voice, speaks, move || open(), texts).boxed_local())
                        });
                        let _ = say.unbounded_send(text);
                    },
                    Some(Down::Hush) => speech = None,
                },
                Some(outcome) = heard.next(), if !heard.is_empty() => (self.tell)(outcome),
                spoken = sounding => {
                    speech = None;
                    if let Err(why) = spoken {
                        failed = true;
                        (self.tell)(Up::Problem(why));
                    }
                }
                () = tokio::time::sleep(POLL), if recording.is_some() => {
                    let Some(now) = &mut recording else { continue };
                    if let Err(why) = now.take() {
                        let number = now.number;
                        recording = None;
                        (self.tell)(Up::Deaf(number, why));
                    } else if now.sound.is_some_and(|sound| sound.elapsed() > LOST) {
                        if let Some(lost) = recording.take() {
                            (self.tell)(Up::Lost(lost.number));
                            heard.push_back(self.hears(lost));
                        }
                    } else if now.samples.len() > LONGEST * now.rate as usize
                        && now.microphone.take().is_some()
                    {
                        let why = "5 minutes are recorded and the microphone is closed: press the key to send them";
                        (self.tell)(Up::Problem(why.to_owned()));
                    }
                }
            }
        }
    }
}

/// What `service` hears in `samples`, or why that is not known.
fn transcribe(
    stt: &Model<Transcriptions>,
    service: &str,
    samples: &[i16],
    rate: u32,
) -> LocalBoxFuture<'static, Result<String, String>> {
    let samples = audio::resample(samples, rate, RATE);
    let request = TranscriptionRequest::new(audio::wav(&samples, RATE))
        .filename("speech.wav".to_owned())
        .content_type("audio/wav");
    let (call, service) = (stt.call(request), service.to_owned());
    async move {
        match tokio::time::timeout(PATIENCE, call).await {
            Ok(answer) => answer
                .map(|answer| answer.text)
                .map_err(|error| failure(&service, &error)),
            Err(_) => Err(failure(&service, &"no answer in a minute")),
        }
    }
    .boxed_local()
}

/// How a text is spoken.
#[derive(Clone)]
struct Manner {
    voice: String,
    speed: f32,
    /// On another server than OpenAI's.
    own: bool,
}

impl Manner {
    /// Raw audio does not say its rate, and a model of somebody's own can have another than
    /// [`RATE`], so that server is asked for this one. Who does not know the wish ignores it.
    fn says(&self, text: impl Into<String>) -> AudioGenerationRequest {
        let rate = self.own.then(|| serde_json::json!({ "sample_rate": RATE }));
        AudioGenerationRequest::new(text, &self.voice)
            .speed(self.speed)
            .format(AudioEncoding::Pcm)
            .additional_params(rate)
    }
}

/// How the failure of `service` is reported.
fn failure(service: &str, why: &dyn std::fmt::Display) -> String {
    format!("{service} failed: {why}. Check that table and that its server runs")
}

/// Says `texts` in order until none is left and the speaker is silent. The
/// next one's audio is asked for as soon as the last one's came, which is
/// while it still plays. Dropping this silences it.
async fn speak<D: Borrow<Device>>(
    tts: Model<Speech>,
    manner: Manner,
    service: String,
    open: impl FnOnce() -> Result<D, String>,
    mut texts: UnboundedReceiver<String>,
) -> Result<(), String> {
    let failed = |why: &dyn std::fmt::Display| failure(&service, why);
    let speaker = open().map_err(|why| format!("cannot speak: {why}"))?;
    let speaker: &Device = speaker.borrow();
    let play = |pcm: &[u8]| {
        let samples = pcm.chunks_exact(2).filter_map(|pair| pair.try_into().ok());
        let samples: Vec<_> = samples.map(i16::from_le_bytes).collect();
        speaker.give(audio::resample(&samples, RATE, speaker.rate))
    };
    let mut silent = false;
    loop {
        if let Some(Some(text)) = texts.next().now_or_never() {
            silent = false;
            let request = manner.says(text);
            let mut audio = tts.stream(request).map_err(|error| failed(&error))?;
            let mut held = VecDeque::<u8>::new();
            loop {
                let next = tokio::time::timeout(PATIENCE, audio.next()).await;
                let Some(item) = next.map_err(|_| failed(&"no audio for a minute"))? else {
                    break;
                };
                if let Item::Event(bytes) = item.map_err(|error| failed(&error))? {
                    held.extend(bytes);
                    let whole = held.len() - held.len() % BLOCK;
                    play(&held.drain(..whole).collect::<Vec<_>>())?;
                }
            }
            play(held.make_contiguous())?;
        } else if speaker.held() > 0 {
            silent = false;
            tokio::time::sleep(POLL).await;
        } else if silent {
            return Ok(());
        } else {
            silent = true;
            tokio::time::sleep(TAIL).await;
        }
    }
}
