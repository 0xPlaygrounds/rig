//! A live voice session on its own thread, the same for every provider: it
//! streams the microphone to the model, plays what the model says, and hands
//! the model's tool calls to whoever holds the [`Handle`]. Nothing here knows
//! what the tools do.

use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::pin::pin;
use std::sync::mpsc::{Receiver, Sender, TryRecvError, channel};
use std::time::{Duration, Instant};

use futures::future::{Either, select};
use rig_harness::rig_core::completion::ToolDefinition;
use rig_harness::rig_core::http_client::{NoBody, Request};
use rig_harness::rig_core::link::socket::Sockets;
use rig_harness::rig_core::link::{Ordered, Protocol};
use rig_harness::rig_core::live::{
    LiveControl, LiveEvent, LiveLane, LiveMedia, LiveSetup, ReplyStatus, Voice, VoiceId,
};
use rig_harness::rig_core::providers::gemini::{GeminiConfig, live::GeminiLive};
use rig_harness::rig_core::providers::openai::{OpenAIConfig, realtime::Realtime};
use rig_harness::rig_core::providers::xai;
use rig_harness::rig_core::session::{Clock, LinkSession};
use rig_http::tungstenite::TungsteniteClient;

use crate::audio::{self, Device, WavWriter};
use crate::echo::EchoCancel;
use crate::trace::Trace;
use serde_json::{Value, json};
use std::sync::Arc;

/// Whose live model answers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Provider {
    OpenAi,
    Gemini,
    Xai,
}

impl Provider {
    pub const ALL: [Self; 3] = [Self::OpenAi, Self::Gemini, Self::Xai];

    /// Its name in settings, in `/voice` and in `RIG_HOME/auth/keys`.
    pub fn name(self) -> &'static str {
        match self {
            Self::OpenAi => "openai",
            Self::Gemini => "gemini",
            Self::Xai => "xai",
        }
    }

    pub fn named(name: &str) -> Option<Self> {
        match name.to_ascii_lowercase().as_str() {
            "openai" | "gpt" => Some(Self::OpenAi),
            "gemini" | "google" => Some(Self::Gemini),
            "xai" | "grok" => Some(Self::Xai),
            _ => None,
        }
    }

    /// The variable its API key is read from when none is saved.
    pub fn key_env(self) -> &'static str {
        match self {
            Self::OpenAi => "OPENAI_API_KEY",
            Self::Gemini => "GEMINI_API_KEY",
            Self::Xai => "XAI_API_KEY",
        }
    }

    /// The voice it speaks in unless another is named: a female one.
    pub fn default_voice(self) -> &'static str {
        match self {
            Self::OpenAi => "marin",
            Self::Gemini => "Kore",
            Self::Xai => "Ara",
        }
    }

    pub fn default_model(self) -> &'static str {
        match self {
            Self::OpenAi => "gpt-realtime",
            Self::Gemini => "gemini-3.1-flash-live-preview",
            Self::Xai => xai::GROK_VOICE_LATEST,
        }
    }
}

/// Where the person's audio comes from.
#[derive(Clone, Debug)]
pub enum Source {
    Microphone,
    /// A local datagram socket to hear instead of a microphone. No devices.
    Wire(PathBuf),
    /// A WAV clip played once as a microphone would, then silence: for tests.
    Clip(PathBuf),
    /// A script in the live model's place, for tests that cost nothing: no
    /// provider is dialed and no device opened. See [`crate::script`].
    Script(PathBuf),
}

/// What a session is opened with.
#[derive(Clone, Debug)]
pub struct Config {
    pub provider: Provider,
    pub model: String,
    pub voice: Option<String>,
    pub key: String,
    pub instructions: String,
    pub tools: Vec<ToolDefinition>,
    pub source: Source,
    /// Play replies on a speaker (ignored on a wire).
    pub speaker: bool,
    /// With `Source::Wire`, send playback to this socket instead of a speaker.
    pub wire_out: Option<PathBuf>,
    /// Keep the microphone open while a reply plays, so the person can speak
    /// over it. Off, the model never hears itself through loudspeakers.
    pub barge_in: bool,
    /// Take the microphone through PipeWire's echo canceller, which also
    /// keeps it open while a reply plays: speaking over it on loudspeakers.
    pub echo_cancel: bool,
    /// The loudness (RMS of 16-bit samples) that opens the microphone's gate;
    /// 0 sends everything. A closed gate sends, and costs, nothing.
    pub gate: u32,
    /// OpenAI audio.input.turn_detection, default semantic VAD.
    pub turn_detection: Option<serde_json::Map<String, Value>>,
    /// Reconcile interrupted requests for the operator, not a test caller.
    pub recover_bursts: bool,
    /// End the session after this long with nothing heard, said or called.
    pub idle_close: Option<Duration>,
    /// Where the session's debug records go.
    pub trace: Trace,
    /// A WAV file to keep everything the microphone took in, sent or not.
    pub record: Option<PathBuf>,
}

/// What the session tells its holder.
#[derive(Clone, Debug, PartialEq)]
pub enum Up {
    Connecting,
    Listening,
    /// What the model heard the person say, whole.
    Heard(String),
    /// What the model said, whole.
    Said(String),
    /// Check an unsupported spoken action against the current roster.
    ClaimCheck(String),
    Call { id: u64, name: String, arguments: String },
    /// The provider wants no result of this call any more: the person spoke
    /// over it, or its reply was cut.
    CallCancelled { id: u64 },
    /// Whether the model's voice sounds, told when it changes.
    Speaking(bool),
    /// How loud the microphone is, from 0 to 255, told when it changes.
    Level(u8),
    /// Cumulative usage, as the provider reports it.
    Usage(String),
    /// The provider refused something; the session goes on.
    Problem(String),
    /// The provider ended a session that had worked, as each does after
    /// some minutes: open another to go on.
    Expired,
    /// The session is over: `Ok` when it was asked to stop.
    Ended(Result<(), String>),
}

/// What the holder tells the session.
#[derive(Clone, Debug)]
pub enum Down {
    Result { id: u64, output: String },
    /// Text for the model that the person did not say, such as news of
    /// the agent's turn. The model answers it aloud.
    Note(String),
    /// Discard this note if its question closes before the line goes quiet.
    Reminder { text: String, open: std::sync::Weak<()> },
    /// Whether the gate may open the microphone by itself. Off, it hears only
    /// what [`Down::MicUntil`] holds it open for.
    OpenMic(bool),
    /// Keep the microphone open until then, however quiet it is and whatever
    /// plays; a time that passed lets the gate decide again.
    MicUntil(Instant),
    /// Stop speaking now, and forget the rest of the reply.
    Interrupt,
    Stop,
}

/// A running session. Dropping it stops the session.
pub struct Handle {
    pub up: Receiver<Up>,
    down: Sender<Down>,
}

impl Handle {
    pub(crate) fn channels() -> (Self, Sender<Up>, Receiver<Down>) {
        let (up, ups) = channel();
        let (down, downs) = channel();
        (Self { up: ups, down }, up, downs)
    }

    pub fn send(&self, down: Down) {
        let _ = self.down.send(down);
    }
}

impl Drop for Handle {
    fn drop(&mut self) {
        let _ = self.down.send(Down::Stop);
    }
}

/// Open a session on a thread of its own. `wake` is called after each [`Up`].
pub fn spawn(config: Config, wake: impl Fn() + Send + 'static) -> std::io::Result<Handle> {
    start(config, None, wake, None)
}

/// Like [`spawn`], but dials `base_url` in place of the provider's API root,
/// such as a local fake of the provider in a test.
pub fn spawn_at(
    config: Config,
    base_url: impl Into<String>,
    wake: impl Fn() + Send + 'static,
) -> std::io::Result<Handle> {
    start(config, Some(base_url.into()), wake, None)
}

/// Like `spawn`, but drop the provider connection and devices at the deadline,
/// even if connecting or waiting for a graceful close.
pub fn spawn_until(
    config: Config,
    wake: impl Fn() + Send + 'static,
    deadline: Instant,
) -> std::io::Result<Handle> {
    start(config, None, wake, Some(deadline))
}

fn start(
    config: Config,
    base_url: Option<String>,
    wake: impl Fn() + Send + 'static,
    deadline: Option<Instant>,
) -> std::io::Result<Handle> {
    let (handle, up, downs) = Handle::channels();
    std::thread::Builder::new()
        .name("rig-voice".to_owned())
        .spawn(move || {
            let tell = move |event: Up| {
                let _ = up.send(event);
                wake();
            };
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build();
            let began = Instant::now();
            tell(Up::Connecting);
            let over = match (&config.source, runtime) {
                (Source::Script(script), _) => {
                    // A script's `said` closes the reply, including preceding calls.
                    let called = std::cell::Cell::new(false);
                    crate::script::run(script, &config, &downs, &|event| {
                        let claim = match &event {
                            Up::Heard(_) => { called.set(false); None }
                            Up::Call { .. } => { called.set(true); None }
                            Up::Said(text) if !called.replace(false) && claims_action(text) => {
                                Some(text.clone())
                            }
                            _ => None,
                        };
                        tell(event);
                        if let Some(text) = claim {
                            tell(Up::ClaimCheck(text));
                        }
                    }).map(|()| Over::Stopped)
                }
                (_, Ok(runtime)) => runtime.block_on(async {
                    let mut io = Io::open(&config)?;
                    bounded(deadline, dial(&config, base_url, &mut io, &downs, &tell)).await
                }),
                (_, Err(error)) => Err(error.to_string()),
            };
            let how = match &over {
                Ok(Over::Stopped) => "stopped".to_owned(),
                Ok(Over::Provider(why)) | Err(why) => why.clone(),
            };
            let lasted = u64::try_from(began.elapsed().as_millis()).unwrap_or(u64::MAX);
            config.trace.record("session_over", json!({"why": how, "lasted_ms": lasted}));
            tell(match over {
                Ok(Over::Stopped) => Up::Ended(Ok(())),
                Ok(Over::Provider(_)) | Err(_) if began.elapsed() > Duration::from_secs(60) => {
                    Up::Expired
                }
                Ok(Over::Provider(why)) => {
                    Up::Ended(Err(format!("the provider ended the session: {why}")))
                }
                Err(why) => Up::Ended(Err(why)),
            });
        })?;
    Ok(handle)
}

async fn bounded(
    deadline: Option<Instant>,
    session: impl Future<Output = Result<Over, String>>,
) -> Result<Over, String> {
    match deadline {
        Some(end) => tokio::time::timeout_at(end.into(), session)
            .await
            .map_err(|_| "voice session reached its time limit".to_owned())?,
        None => session.await,
    }
}

enum Over {
    Stopped,
    Provider(String),
}

fn session_extra(provider: Provider, detection: Option<&serde_json::Map<String, Value>>) -> Option<Value> {
    (provider == Provider::OpenAi).then(|| {
        let vad = detection.map_or_else(|| json!({"type":"semantic_vad"}), |map| json!(map));
        json!({"audio": {"input": {"turn_detection": vad}}})
    })
}

async fn dial(
    config: &Config,
    base_url: Option<String>,
    io: &mut Io,
    downs: &Receiver<Down>,
    tell: &impl Fn(Up),
) -> Result<Over, String> {
    let setup = LiveSetup {
        model: config.model.clone(),
        instructions: config.instructions.clone(),
        voice: config.voice.clone().map(VoiceId::Named),
        tools: config.tools.clone(),
        extra: session_extra(config.provider, config.turn_detection.as_ref()),
        ..LiveSetup::default()
    };
    let text = |error: &dyn std::fmt::Display| error.to_string();
    match config.provider {
        Provider::OpenAi => {
            let mut provider = OpenAIConfig::new(config.key.clone());
            if let Some(url) = base_url {
                provider = provider.with_base_url(url);
            }
            let dial = provider.realtime_socket(&config.model).map_err(|e| text(&e))?;
            converse(Realtime::new(setup), dial, config, io, downs, tell).await
        }
        Provider::Gemini => {
            let mut provider = GeminiConfig::new(config.key.clone());
            if let Some(url) = base_url {
                provider = provider.with_base_url(url);
            }
            let dial = provider.live_socket().map_err(|e| text(&e))?;
            converse(GeminiLive::new(setup), dial, config, io, downs, tell).await
        }
        Provider::Xai => {
            let mut provider = OpenAIConfig::with_key(&xai::DIALECT, config.key.clone());
            if let Some(url) = base_url {
                provider = provider.with_base_url(url);
            }
            let dial = xai::live::socket(&provider, &config.model).map_err(|e| text(&e))?;
            converse(xai::live::new(setup), dial, config, io, downs, tell).await
        }
    }
}

/// A frame of the microphone, in milliseconds.
pub(crate) const FRAME_MS: u64 = 40;
/// How long the gate stays open after the last loud frame: the silence a
/// provider needs to hear before it takes the turn as ended.
const HANG: Duration = Duration::from_millis(1400);
/// How long the microphone stays closed after the speaker's queue emptied:
/// the device still plays its own buffer, and the room rings.
const ECHO_TAIL: Duration = Duration::from_millis(700);
/// How long the model must have been silent before it is told a note.
const NOTE_AFTER: Duration = Duration::from_millis(1200);
/// How much is sent of what came just before the gate opened.
const PRE_ROLL: usize = 10;

/// The devices, kept across sessions.
struct Io {
    microphone: Option<Device>,
    clip: Option<(VecDeque<i16>, u32)>,
    speaker: Option<Device>,
    wire: Option<audio::Wire>,
    /// The echo canceller the devices play and record through. Last, so it
    /// is unloaded after their streams close.
    echo: Option<EchoCancel>,
}

impl Io {
    fn open(config: &Config) -> Result<Self, String> {
        let (mut microphone, mut clip) = (None, None);
        let mut wire = None;
        let cancelled = config.echo_cancel && matches!(config.source, Source::Microphone);
        let echo = cancelled.then(EchoCancel::load).transpose()?;
        match &config.source {
            Source::Wire(input) => {
                let output = config.wire_out.as_deref().ok_or("missing wire output path")?;
                wire = Some(audio::Wire::open(input, output)?);
            }
            Source::Microphone => microphone = Some(audio::microphone()?),
            Source::Clip(path) => {
                let (samples, rate) = audio::read_wav(path)?;
                clip = Some((samples.into(), rate));
            }
            Source::Script(_) => {}
        }
        let speaker = (config.speaker && wire.is_none()).then(audio::speaker).transpose()?;
        if let Some(echo) = &echo {
            echo.adopt(speaker.is_some())?;
        }
        Ok(Self {
            microphone,
            clip,
            speaker,
            wire,
            echo,
        })
    }

    /// A stalled loop must not burst a backlog of wire audio.
    fn next_tick(&self, due: Duration, now: Duration) -> Duration {
        let frame = Duration::from_millis(FRAME_MS);
        if self.wire.is_some() && now >= due + frame {
            now + frame
        } else {
            due + frame
        }
    }

    /// The next `count` samples at `rate`, padded with silence.
    fn frame(&mut self, rate: u32, count: usize) -> Result<Vec<i16>, String> {
        let mut frame = if let Some(wire) = &mut self.wire {
            wire.tick(rate)
        } else if let Some(microphone) = &self.microphone {
            let wanted = count as u64 * u64::from(microphone.rate) / u64::from(rate.max(1));
            // The microphone runs from before the session is ready, and this
            // side takes it at its own rate: what it holds beyond a few frames
            // is a delay that never shrinks. Drop it, so a frame read now was
            // spoken now, which the echo gate relies on.
            let late = microphone.held().saturating_sub(3 * wanted as usize);
            microphone.take(late)?;
            audio::resample(&microphone.take(wanted as usize)?, microphone.rate, rate)
        } else if let Some((clip, clip_rate)) = &mut self.clip {
            let wanted = count as u64 * u64::from(*clip_rate) / u64::from(rate.max(1));
            let wanted = (wanted as usize).min(clip.len());
            let taken: Vec<i16> = clip.drain(..wanted).collect();
            audio::resample(&taken, *clip_rate, rate)
        } else {
            Vec::new()
        };
        frame.resize(count, 0);
        Ok(frame)
    }

    fn play(&mut self, pcm: &[u8], rate: u32) -> Result<(), String> {
        if self.speaker.is_none() && self.wire.is_none() {
            return Ok(());
        }
        let samples: Vec<i16> = pcm
            .chunks_exact(2)
            .map(|pair| i16::from_le_bytes([pair[0], pair[1]]))
            .collect();
        if let Some(wire) = &mut self.wire {
            wire.give(&samples, rate);
        } else if let Some(speaker) = &self.speaker {
            speaker.give(audio::resample(&samples, rate, speaker.rate))?;
        }
        Ok(())
    }

    /// Drop what the microphone holds: it heard the speaker.
    fn deafen(&self) {
        if let Some(microphone) = &self.microphone {
            let _ = microphone.take(usize::MAX);
        }
    }

    fn hush(&mut self) {
        if let Some(wire) = &mut self.wire {
            wire.hush();
        }
        if let Some(speaker) = &self.speaker {
            let _ = speaker.take(usize::MAX);
        }
    }

    /// How much audio was given to the speaker and did not sound yet.
    fn unheard(&self) -> Duration {
        self.speaker.as_ref().map_or(Duration::ZERO, |speaker| {
            Duration::from_secs_f64(speaker.held() as f64 / f64::from(speaker.rate.max(1)))
        })
    }

    fn playing(&self) -> bool {
        self.wire.as_ref().is_some_and(audio::Wire::playing)
            || self.speaker.as_ref().is_some_and(|speaker| speaker.held() > 0)
    }
}

/// The microphone's loudness over some frames: for choosing the gate.
#[derive(Default)]
struct Levels {
    frames: u32,
    sent: u32,
    peak: u32,
    sum: u64,
}

impl Levels {
    fn note(&mut self, loudness: u32, sent: bool) {
        self.frames += 1;
        self.sent += u32::from(sent);
        self.peak = self.peak.max(loudness);
        self.sum += u64::from(loudness);
    }

    fn json(self) -> serde_json::Value {
        let mean = self.sum / u64::from(self.frames.max(1));
        json!({"frames": self.frames, "sent": self.sent, "peak": self.peak, "mean": mean})
    }
}

fn loudness(frame: &[i16]) -> u32 {
    let sum: f64 = frame.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
    (sum / frame.len().max(1) as f64).sqrt() as u32
}

/// A loudness as [`Up::Level`] tells it: in steps coarse enough that a room's
/// noise is not news.
fn level(loudness: u32) -> u8 {
    const LOUD: u32 = 8_192;
    const STEP: u32 = 16;
    let steps = loudness.min(LOUD) * STEP / LOUD;
    u8::try_from((steps * STEP).min(255)).unwrap_or(u8::MAX)
}

/// The calls that wait for a result, by the id the holder knows them by.
#[derive(Default)]
struct Calls {
    waiting: HashMap<u64, (u64, String)>,
    last: u64,
}

impl Calls {
    /// A call the provider announced; its id for the holder.
    fn announced(&mut self, reply: u64, call: String) -> u64 {
        self.last += 1;
        self.waiting.insert(self.last, (reply, call));
        self.last
    }

    /// The provider's ids of call `id`, which no longer waits.
    fn answered(&mut self, id: u64) -> Option<(u64, String)> {
        self.waiting.remove(&id)
    }

    /// The provider's side of a call ended. One still waiting then never gets
    /// its result: what to tell the holder.
    fn ended(&mut self, reply: u64, call: &str) -> Option<Up> {
        let waiting = |(_, (of, known)): &(&u64, &(u64, String))| *of == reply && known == call;
        let id = self.waiting.iter().find(waiting).map(|(id, _)| *id)?;
        self.waiting.remove(&id);
        Some(Up::CallCancelled { id })
    }

    /// Whether every call has its result, so that a note may be sent.
    fn is_empty(&self) -> bool {
        self.waiting.is_empty()
    }
}

/// Only direct, first-person or subjectless confirmations, not recaps or status.
fn claims_action(text: &str) -> bool {
    static CLAIM: std::sync::LazyLock<Result<regex::Regex, regex::Error>> =
        std::sync::LazyLock::new(|| regex::Regex::new(concat!(
            r"(?ix)^\s*(?:(?:all\s*right|okay|ok|sure|done)[,.!—:\s]+)?",
            r"(?:(?:i(?:['’](?:m|ve)|\s+(?:am|have))?\s+)?(?:just\s+)?",
            r"(?:switch(?:ing|ed)\s+(?:over\s+)?to|sent|sending|stopped|stopping|",
            r"allowed|denied|answered|created|clos(?:ed|ing)\s+agent)|",
            r"(?:(?:you|we)(?:['’]re|\s+are)\s+)?now\s+on\s+agent\s+\w+)\b",
        )));
    CLAIM.as_ref().is_ok_and(|pattern| pattern.is_match(text))
}

#[derive(Debug, PartialEq)]
enum FollowUp {
    Recover(String),
    Check(String),
}

/// Collect requests across interrupted replies until a substantive completion
/// has settled. Input transcripts can trail even the end of a reply.
#[derive(Default)]
struct Burst {
    utterances: Vec<(Option<String>, String)>,
    fragments: String,
    calls: Vec<String>,
    spoken: String,
    output: bool,
    cut: bool,
    completed: bool,
}

impl Burst {
    fn observe<E>(&mut self, event: &LiveEvent<E>) {
        match event {
            // Reserve the spoken order even if transcriptions finish out of order.
            LiveEvent::PersonStarted { item: Some(id) } => {
                self.utterances.push((Some(id.clone()), String::new()));
            }
            LiveEvent::Heard { item, text, done, .. } => {
                if let Some(id) = item {
                    // A partial transcription is not a request.
                    if !done {
                        return;
                    }
                    let slot = self.utterances.iter_mut().find(|(key, _)| key.as_ref() == Some(id));
                    if let Some((_, words)) = slot {
                        words.clone_from(text);
                    } else {
                        self.utterances.push((item.clone(), text.clone()));
                    }
                } else if *done {
                    self.fragments.clear();
                    self.utterances.push((None, text.clone()));
                } else {
                    self.fragments.push_str(text);
                }
            }
            LiveEvent::ReplyStarted { .. } => {
                self.output = false;
                self.spoken.clear();
            }
            LiveEvent::Audio(_) => self.output = true,
            LiveEvent::Said { text, done, .. } => {
                self.output |= !text.is_empty();
                if *done {
                    self.spoken.clear();
                }
                self.spoken.push_str(text);
            }
            LiveEvent::ToolCall { name, arguments, .. } => {
                self.output = true;
                self.calls.push(format!("{name} {arguments}"));
            }
            LiveEvent::ReplyEnded { status, .. } => {
                // Providers without item ids or final captions (Gemini).
                self.finish_fragments();
                self.cut |= *status == ReplyStatus::Cut && !self.output;
                self.completed = *status == ReplyStatus::Completed && self.output;
            }
            _ => {}
        }
    }

    fn finish_fragments(&mut self) {
        if !self.fragments.is_empty() {
            self.utterances.push((None, std::mem::take(&mut self.fragments)));
        }
    }

    fn settle(&mut self, trace: &Trace) -> Option<FollowUp> {
        if !self.completed {
            return None;
        }
        self.finish_fragments();
        let burst = std::mem::take(self);
        let utterances: Vec<_> = burst.utterances.iter().map(|(_, s)| s.trim())
            .filter(|s| !s.is_empty()).collect();
        if utterances.is_empty() || (!burst.cut && utterances.len() == 1) {
            // A tool result can start a separate provider reply immediately.
            // Its confirmation still belongs to the same unsettled turn.
            return (burst.calls.is_empty() && claims_action(&burst.spoken))
                .then_some(FollowUp::Check(burst.spoken));
        }
        trace.record("recovered", json!({"utterances": utterances, "calls": burst.calls}));
        let said = utterances.iter().enumerate().map(|(i, s)| format!("{}. {s}", i + 1))
            .collect::<Vec<_>>().join(" ");
        let called = if burst.calls.is_empty() { "no tools".to_owned() } else { burst.calls.join("; ") };
        Some(FollowUp::Recover(format!(
            "{} The person said several things in a row and your replies to the earlier ones \
             were cut off before you acted. They said, in order: {said} Since then you called: \
             {called}. Do now, in order, each request among them that you have not done yet, \
             one tool call each. Do not repeat anything already done. If nothing is missing, \
             say nothing.", crate::plugin::FROM_RIG
        )))
    }
}

async fn converse<M>(
    machine: M,
    dial: Request<NoBody>,
    config: &Config,
    io: &mut Io,
    downs: &Receiver<Down>,
    tell: &impl Fn(Up),
) -> Result<Over, String>
where
    M: Voice,
    M::Link: Protocol<Dial = Request<NoBody>, Up = String, Down = String, Lane = LiveLane, Mode = Ordered>,
{
    let failed = |error: &dyn std::fmt::Display| error.to_string();
    let (input_rate, output_rate) = (machine.input_format().rate(), machine.output_format().rate());
    let frame_len = (u64::from(input_rate) * FRAME_MS / 1000) as usize;
    let clock = Instant::now();
    let mut session = LinkSession::open(machine, &Sockets::new(TungsteniteClient::new()), dial);
    let trace = &config.trace;
    if trace.on() {
        session = session.with_observer(Arc::new(trace.clone()));
    }
    let record = config.record.as_deref();
    let mut recording = record.and_then(|path| WavWriter::create(path, input_rate).ok());
    // The gate as last traced, and the microphone's levels since.
    let (mut traced, mut levels, mut levels_at) = ((false, false), Levels::default(), Duration::ZERO);
    let mut sounded = true;
    let mut next_frame = None::<Duration>;
    let mut calls = Calls::default();
    // The reply that may still sound, and how much of its audio came.
    let mut sounding = None::<(u64, Duration)>;
    let mut open_mic = true;
    let (mut mic_until, mut told_level, mut told_speaking) = (Duration::ZERO, 0_u8, false);
    // The gate: when it was last loud, and the frames from just before it.
    let (mut loud_at, mut recent) = (None::<Duration>, VecDeque::<Vec<u8>>::new());
    // When the speaker last held something, for the echo that follows it.
    let mut played_at = None::<Duration>;
    let (mut active_at, mut stopping, mut over) = (Duration::ZERO, false, None::<Over>);
    // Transcript pieces of a provider that marks none whole.
    let (mut heard, mut said) = (String::new(), String::new());
    // A provider may send the pieces and then the whole: say each text once.
    let last = std::cell::RefCell::new(String::new());
    let flush = |text: &mut String, up: fn(String) -> Up| {
        let whole = std::mem::take(text).trim().to_owned();
        if !whole.is_empty() && *last.borrow() != whole {
            last.replace(whole.clone());
            tell(up(whole));
        }
    };
    let mut problem = None::<String>;
    // Notes wait until the model is silent: a provider refuses text sent
    // while it replies. `settled_at` is when it was last busy.
    let (mut notes, mut replying, mut settled_at) = (VecDeque::new(), false, Duration::ZERO);
    let mut burst = Burst::default();
    let mut speaking = false;
    let connect_by = Duration::from_secs(20);
    loop {
        let turned = {
            let turn = pin!(session.turn(&clock));
            let tick = pin!(clock.wait_until(next_frame.unwrap_or(connect_by)));
            match select(tick, turn).await {
                Either::Left(((), _)) => None,
                Either::Right((turned, _)) => Some(turned.map_err(|e| failed(&e))?),
            }
        };
        let now = clock.now();
        let ended = turned.is_some_and(|turned| turned.is_break());
        if turned.is_none() {
            let Some(due) = next_frame else {
                return Err("no answer from the provider in 20 seconds".to_owned());
            };
            next_frame = Some(io.next_tick(due, now));
            loop {
                match downs.try_recv() {
                    Ok(Down::Result { id, output }) => {
                        if let Some((reply, call)) = calls.answered(id) {
                            settled_at = now;
                            trace.record("result_sent", json!({"id": id}));
                            let result = LiveControl::ToolResult { reply, call, output };
                            if session.control(now, result).map_err(|e| failed(&e))?.is_break() {
                                over.get_or_insert(Over::Provider("the session closed".to_owned()));
                            }
                            active_at = now;
                        }
                    }
                    Ok(Down::Note(note)) => notes.push_back((note, None)),
                    Ok(Down::Reminder { text, open }) => notes.push_back((text, Some(open))),
                    Ok(Down::OpenMic(open)) => open_mic = open,
                    Ok(Down::MicUntil(until)) => {
                        mic_until = now + until.saturating_duration_since(Instant::now());
                        // The person speaks: nothing talks over them.
                        if mic_until > now {
                            io.hush();
                        }
                    }
                    Ok(Down::Interrupt) => {
                        let unheard = io.unheard();
                        io.hush();
                        if let Some((reply, came)) = sounding.take() {
                            trace.record("interrupted", json!({"reply": reply}));
                            let cut = LiveControl::Cut { reply, played: came.saturating_sub(unheard) };
                            if session.control(now, cut).map_err(|e| failed(&e))?.is_break() {
                                over.get_or_insert(Over::Provider("the session closed".to_owned()));
                            }
                        }
                    }
                    Ok(Down::Stop) | Err(TryRecvError::Disconnected) => {
                        if !stopping {
                            stopping = true;
                            over = Some(Over::Stopped);
                            io.hush();
                            let _ = session.control(now, LiveControl::Close);
                        }
                        break;
                    }
                    Err(TryRecvError::Empty) => break,
                }
            }
            let idles = calls.is_empty() && !replying;
            if idles && config.idle_close.is_some_and(|idle| now > active_at + idle) && !stopping {
                stopping = true;
                over = Some(Over::Stopped);
                let _ = session.control(now, LiveControl::Close);
            }
            let playing = io.playing();
            let mut samples = io.frame(input_rate, frame_len)?;
            if playing {
                played_at = Some(now);
            }
            // Loudspeakers feed the reply back into the microphone, and for
            // a moment after the last sample left the queue.
            // Wires never loop playback back into the input, so a peer can
            // answer immediately after the last packet, with no echo tail.
            let held_open = now < mic_until;
            let echo = !held_open
                && !config.barge_in
                && io.echo.is_none()
                && match &io.wire {
                    Some(_) => playing,
                    None => played_at.is_some_and(|at| now < at + ECHO_TAIL),
                };
            if echo {
                if io.wire.is_some() {
                    samples.fill(0);
                }
                io.deafen();
            }
            // The key is up: the provider gets the silence that ends the turn, and
            // nothing of the room.
            if !open_mic && !held_open {
                samples.fill(0);
            }
            if held_open || (open_mic && loudness(&samples) >= config.gate && !echo) {
                loud_at = Some(now);
            }
            // Semantic VAD can need more silence than HANG. Automatic turns
            // ignore EndOfSpeech, so keep feeding frames until speech_stopped.
            let open = !echo && (speaking || loud_at.is_some_and(|at| now < at + HANG));
            let loud = loudness(&samples);
            levels.note(loud, open);
            let shown = if open { level(loud) } else { 0 };
            if shown != told_level {
                told_level = shown;
                tell(Up::Level(shown));
            }
            if playing != told_speaking {
                told_speaking = playing;
                tell(Up::Speaking(playing));
            }
            if traced != (open, echo) {
                traced = (open, echo);
                trace.record("gate", json!({"open": open, "echo": echo, "loudness": loud, "gate": config.gate}));
            }
            if now >= levels_at + Duration::from_secs(5) {
                levels_at = now;
                trace.record("levels", std::mem::take(&mut levels).json());
            }
            let quiet = !replying && calls.is_empty() && !speaking && !open && now >= settled_at + NOTE_AFTER;
            if quiet && !stopping && let Some(action) = burst.settle(trace) {
                match action {
                    FollowUp::Recover(note) => notes.push_front((note, None)),
                    FollowUp::Check(text) => tell(Up::ClaimCheck(text)),
                }
            }
            if quiet && !stopping && let Some((note, open)) = notes.pop_front()
                && open.is_none_or(|token| token.upgrade().is_some())
            {
                trace.record("note_sent", json!({"text": note}));
                // The answer to it takes a moment to begin.
                settled_at = now + NOTE_AFTER;
                active_at = now;
                if session.control(now, LiveControl::Text(note)).map_err(|e| failed(&e))?.is_break() {
                    over.get_or_insert(Over::Provider("the session closed".to_owned()));
                }
            }
            let bytes: Vec<u8> = samples.into_iter().flat_map(i16::to_le_bytes).collect();
            if let Some(recording) = &mut recording {
                recording.write(&bytes);
            }
            if stopping {
            } else if open {
                active_at = now;
                for audio in recent.drain(..).chain([bytes]) {
                    let media = LiveMedia::Audio(audio.into());
                    if session.media(now, media).map_err(|e| failed(&e))?.is_break() {
                        over.get_or_insert(Over::Provider("the session closed".to_owned()));
                    }
                }
            } else {
                if loud_at.take().is_some() {
                    let _ = session.media(now, LiveMedia::EndOfSpeech);
                }
                recent.push_back(bytes);
                if echo {
                    recent.clear();
                }
                while recent.len() > PRE_ROLL {
                    recent.pop_front();
                }
            }
        }
        while let Some(event) = session.event() {
            if config.recover_bursts {
                burst.observe(&event);
            }
            match event {
                LiveEvent::Ready { .. } => {
                    let took = u64::try_from(now.as_millis()).unwrap_or(u64::MAX);
                    trace.record("ready", json!({"connect_ms": took, "input_rate": input_rate, "output_rate": output_rate}));
                    next_frame = Some(now);
                    active_at = now;
                    tell(Up::Listening);
                }
                LiveEvent::Heard { text, done, .. } => {
                    if done {
                        heard.clear();
                    }
                    heard.push_str(&text);
                    if done {
                        flush(&mut heard, Up::Heard);
                    }
                }
                LiveEvent::Said { text, done, .. } => {
                    flush(&mut heard, Up::Heard);
                    if done {
                        said.clear();
                    }
                    said.push_str(&text);
                    if done {
                        flush(&mut said, Up::Said);
                    }
                }
                LiveEvent::ReplyStarted { reply, .. } => {
                    trace.record("reply_started", json!({"reply": reply}));
                    sounded = false;
                    sounding = Some((reply, Duration::ZERO));
                    (replying, settled_at) = (true, now);
                    flush(&mut heard, Up::Heard);
                }
                LiveEvent::ReplyEnded { reply, status, .. } => {
                    trace.record("reply_ended", json!({"reply": reply, "status": format!("{status:?}")}));
                    (replying, settled_at) = (false, now);
                    flush(&mut said, Up::Said);
                }
                LiveEvent::PersonStarted { .. } => {
                    speaking = config.provider == Provider::OpenAi;
                    trace.record("person_started", json!({}));
                    io.hush();
                }
                LiveEvent::PersonStopped => {
                    speaking = false;
                    settled_at = now;
                    trace.record("person_stopped", json!({}));
                }
                LiveEvent::Audio(chunk) => {
                    if !std::mem::replace(&mut sounded, true) {
                        trace.record("reply_sounded", json!({}));
                    }
                    active_at = now;
                    played_at = Some(now);
                    if let Some((_, came)) = &mut sounding {
                        let samples = chunk.data.len() as f64 / 2.0;
                        *came += Duration::from_secs_f64(samples / f64::from(output_rate.max(1)));
                    }
                    io.play(&chunk.data, output_rate)?;
                }
                LiveEvent::ToolCall { reply, call, name, arguments } => {
                    flush(&mut heard, Up::Heard);
                    active_at = now;
                    let id = calls.announced(reply, call);
                    trace.record("call", json!({"id": id, "name": name.to_string()}));
                    tell(Up::Call {
                        id,
                        name: name.to_string(),
                        arguments: arguments.to_string(),
                    });
                }
                LiveEvent::ToolCallEnded { reply, call, .. } => {
                    if let Some(cancelled) = calls.ended(reply, &call) {
                        settled_at = now;
                        trace.record("call_cancelled", json!({"call": call}));
                        tell(cancelled);
                    }
                }
                LiveEvent::Usage { usage, .. } => {
                    trace.record("usage", json!({
                        "input_tokens": usage.input_tokens,
                        "output_tokens": usage.output_tokens,
                        "input_audio_tokens": usage.input_audio_tokens,
                        "output_audio_tokens": usage.output_audio_tokens,
                        "input_text_tokens": usage.input_text_tokens,
                        "output_text_tokens": usage.output_text_tokens,
                        "input_cached_tokens": usage.input_cached_tokens,
                        "session_seconds": usage.session_time.map(|time| time.as_secs_f64()),
                    }));
                    tell(Up::Usage(format!("{usage:?}")));
                }
                // A refusal need not end the session: the link's end says so.
                LiveEvent::Error(error) => {
                    trace.record("problem", json!({"error": error.to_string()}));
                    problem = Some(error.to_string());
                    tell(Up::Problem(error.to_string()));
                }
                LiveEvent::Ended(reason) => {
                    over.get_or_insert(Over::Provider(reason));
                }
                _ => {}
            }
        }
        if ended {
            // What the provider refused says more than how the link closed.
            return Ok(match (over, problem) {
                (Some(Over::Stopped), _) => Over::Stopped,
                (_, Some(problem)) => Over::Provider(problem),
                (Some(over), None) => over,
                (None, None) => Over::Provider("the link closed".to_owned()),
            });
        }
    }
}


#[cfg(all(test, unix))]
mod tests;
