//! A call without a key at the end of each sentence, for a program that has agents
//! elsewhere: the microphone is open from a press to the next, [`Sentences`] finds where
//! what is said ends, and answers are spoken as they come. It knows calls by their
//! number, and its holder knows whom each is for.
//!
//! While the speaker sounds the microphone is not listened to, as on loudspeakers it
//! would hear the answer. `voice.barge_in` has it listen all the same, for headphones, and
//! `voice.echo_cancel` takes the answer out of what it hears.

use std::borrow::Borrow;
use std::rc::Rc;
use std::time::Duration;

use super::lane::{Asked, Lane};
use super::*;
use crate::audio::Sounds;
use crate::echo::EchoCancel;
use crate::sentence::{Cut, FRAME_MS, Pauses, Sentences, is_whole};
use crate::sentences::opening;
use crate::trial::note;

/// How often the microphone is emptied.
const TICK: Duration = Duration::from_millis(20);
/// How long the room rings, and the device plays its own buffer, once the speaker has
/// nothing more.
const RINGS: Duration = Duration::from_millis(700);
/// A server of one's own puts a model away that is not used for some minutes, and then
/// takes its time for the first sentence.
const COLD: Duration = Duration::from_secs(240);

/// What a call tells.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Event {
    /// Whether the microphone is open.
    Listens(bool),
    /// A sentence of the call of this number.
    Said {
        call: u64,
        text: String,
    },
    /// Nothing more comes of that call.
    Over(u64),
    Problem(String),
    /// The microphone is held open, and nobody was heard for so long that nobody can be there.
    Quiet(u64),
}

/// A live model thinks for itself, so here only the pipeline hears and speaks. Without it
/// nothing is sent to anybody, whatever keys there are.
fn usable(settings: &VoiceSettings) -> Result<(), String> {
    const SET: &str = "set provider = \"pipeline\" in [voice], and name what hears in [voice.stt] \
                       and what speaks in [voice.tts]";
    let tables = settings.stt.base_url.is_some() || settings.tts.base_url.is_some();
    match settings.provider.as_deref() {
        Some(name) if named(name).is_some() => Ok(()),
        None if tables => Ok(()),
        Some(name) => Err(format!(
            "voice.provider is `{name}`, which she does not use: {SET}"
        )),
        None => Err(format!("none is set up: {SET}")),
    }
}

enum Down {
    /// For as long as somebody holds a key, or else until it is closed.
    Open(u64, bool),
    /// Nobody holds it any more, and it goes on.
    Stays,
    Close,
    /// Closes it, and forgets what was said.
    Drop,
    Say {
        answer: u64,
        text: String,
        done: bool,
    },
    Hush,
}

/// The ears and the mouth. Dropped, both are closed.
pub struct Calls {
    down: UnboundedSender<Down>,
    /// The call whose microphone may be open. A close overtakes the search for one.
    wanted: Arc<Mutex<Option<u64>>>,
    interrupt: AbortHandle,
}

impl Calls {
    /// With the two services that `settings` name, by `http`. Nothing is open yet.
    ///
    /// # Errors
    /// Names the setting that cannot be used.
    pub fn new(
        settings: &VoiceSettings,
        home: &Path,
        http: &DynHttpClient,
        tell: impl Fn(Event) + Send + 'static,
    ) -> Result<Self, String> {
        let (stt, tts) = (&settings.stt, &settings.tts);
        usable(settings)?;
        let hears = Service::new("voice.stt", &stt.base_url, &stt.key_env, home, http)?;
        let speaks = Service::new("voice.tts", &tts.base_url, &tts.key_env, home, http)?;
        let wanted = Arc::new(Mutex::new(None));
        let worker = Worker {
            wanted: wanted.clone(),
            stt: hears
                .client
                .transcription(hears.or("model", &stt.model, TRANSCRIBER)?),
            tts: speaks
                .client
                .audio_generation(speaks.or("model", &tts.model, GPT_4O_MINI_TTS)?),
            voice: Manner {
                voice: speaks.or("voice", &tts.voice, Provider::OpenAi.default_voice())?,
                speed: tts.speed.unwrap_or(1.0),
                own: !speaks.openai,
            },
            hears: hears.named("speech to text"),
            speaks: speaks.named("text to speech"),
            warms: (!hears.openai, !speaks.openai),
            devices: crate::trial::devices(),
            gate: settings.gate,
            barge_in: settings.barge_in,
            echo_cancel: settings.echo_cancel,
            mute: settings.mute,
            tell: Box::new(tell),
        };
        let runtime = rig_http::runtime::handle().map_err(|error| error.to_string())?;
        let (down, downs) = unbounded();
        let (interrupt, stop) = AbortHandle::new_pair();
        std::thread::Builder::new()
            .name("rig-call".to_owned())
            .spawn(move || _ = runtime.block_on(Abortable::new(worker.run(downs), stop)))
            .map_err(|error| error.to_string())?;
        Ok(Self {
            down,
            wanted,
            interrupt,
        })
    }

    fn want(&self, call: Option<u64>) {
        *self.wanted.lock().unwrap_or_else(|e| e.into_inner()) = call;
    }

    /// Opens the microphone for the call of this number, and stops what is spoken. All that is said while
    /// it is `held` is one thing. Else each sentence is told as it ends.
    pub fn open(&self, call: u64, held: bool) {
        self.want(Some(call));
        let _ = self.down.unbounded_send(Down::Open(call, held));
    }

    /// It was held, and goes on without that.
    pub fn stays(&self) {
        let _ = self.down.unbounded_send(Down::Stays);
    }

    /// Closes the microphone and forgets what was said in this call.
    pub fn forget(&self) {
        self.want(None);
        let _ = self.down.unbounded_send(Down::Drop);
    }

    /// Closes the microphone. What was said until then is still told.
    pub fn close(&self) {
        self.want(None);
        let _ = self.down.unbounded_send(Down::Close);
    }

    /// Speaks the sentences of `text` that are whole and were not spoken, which is the
    /// `answer` of this number as far as it is there.
    pub fn say(&self, answer: u64, text: String, done: bool) {
        let _ = self.down.unbounded_send(Down::Say { answer, text, done });
    }

    /// Stops what is spoken.
    pub fn hush(&self) {
        let _ = self.down.unbounded_send(Down::Hush);
    }
}

impl Drop for Calls {
    fn drop(&mut self) {
        self.want(None);
        self.interrupt.abort();
    }
}

struct Worker {
    wanted: Arc<Mutex<Option<u64>>>,
    stt: Model<Transcriptions>,
    tts: Model<Speech>,
    voice: Manner,
    hears: String,
    speaks: String,
    /// Whether each of the two is somebody's own, and costs nothing.
    warms: (bool, bool),
    devices: Devices,
    gate: Option<u32>,
    barge_in: bool,
    echo_cancel: bool,
    mute: bool,
    tell: Box<dyn Fn(Event) + Send>,
}

/// An open microphone.
struct Ear {
    call: u64,
    microphone: Device,
    low_pass: LowPass,
    /// What is no whole frame yet.
    rest: Vec<i16>,
    sentences: Sentences,
    /// While it is held, when there was last a sound.
    sound: Option<Instant>,
    /// Whether the device has given anything yet.
    begun: bool,
    cancels: Option<Cancels>,
}

/// What keeps her voice out of an open microphone. Its speaker is there for as long as
/// the microphone, as the sound server takes a moment to lead a new one through it.
struct Cancels {
    speaker: Option<Rc<Device>>,
    /// Last, so that it goes once the streams through it are closed.
    _echo: Option<EchoCancel>,
}

/// A speaker for one answer. What is left of that goes with it.
struct Lent(Rc<Device>);

impl Borrow<Device> for Lent {
    fn borrow(&self) -> &Device {
        &self.0
    }
}

impl Drop for Lent {
    fn drop(&mut self) {
        let _ = self.0.take(usize::MAX);
    }
}

/// What is known of the sentence that is said now, from a pause in it on.
#[derive(Default)]
struct Ahead {
    coming: Option<Asked<Result<String, String>>>,
    there: Option<Result<String, String>>,
    /// It was quiet for long enough, if that is a sentence.
    may_end: bool,
}

impl Ahead {
    /// The transcript, or what becomes it.
    fn take(&mut self) -> Option<LocalBoxFuture<'static, Result<String, String>>> {
        let Self { coming, there, .. } = std::mem::take(self);
        let there = there.map(|there| std::future::ready(there).boxed_local());
        there.or(coming.map(|coming| coming.answer))
    }

    /// The sentence goes on, or is none.
    fn forget(&mut self, lane: &Lane) {
        if let Some(coming) = std::mem::take(self).coming {
            lane.give_up(coming);
        }
    }
}

fn told(call: u64, heard: Result<String, String>) -> Option<Event> {
    match heard {
        Ok(text) if text.trim().is_empty() => None,
        Ok(text) => Some(Event::Said {
            call,
            text: text.trim().to_owned(),
        }),
        Err(why) => Some(Event::Problem(why)),
    }
}

impl Worker {
    fn start(&self, call: u64, held: bool) -> Result<Option<Ear>, String> {
        let wanted = || self.wanted.lock().unwrap_or_else(|e| e.into_inner());
        if *wanted() != Some(call) {
            return Ok(None);
        }
        let microphone =
            (self.devices.microphone)().map_err(|why| format!("cannot listen: {why}"))?;
        // Held, so that no close comes in between.
        let still = wanted();
        if *still != Some(call) {
            return Ok(None);
        }
        microphone.start()?;
        drop(still);
        let cancels = self.echo_cancel.then(|| self.cancels()).transpose();
        let cancels = cancels.unwrap_or_else(|why| {
            (self.tell)(Event::Problem(format!(
                "{why}. She cannot hear you while she speaks"
            )));
            None
        });
        Ok(Some(Ear {
            call,
            low_pass: LowPass::new(microphone.rate, RATE),
            microphone,
            rest: Vec::new(),
            sentences: Sentences::new(
                if held {
                    Pauses::HELD
                } else {
                    crate::trial::pauses()
                },
                self.gate,
            ),
            sound: held.then(Instant::now),
            begun: false,
            cancels,
        }))
    }

    fn cancels(&self) -> Result<Cancels, String> {
        let speaker = (!self.mute).then(|| (self.devices.speaker)()).transpose()?;
        Ok(Cancels {
            _echo: crate::trial::echo(speaker.is_some())?,
            speaker: speaker.map(Rc::new),
        })
    }

    async fn run(self, mut downs: UnboundedReceiver<Down>) {
        let mut ear = None::<Ear>;
        let (mut ahead, mut lane) = (Ahead::default(), Lane::new(self.warms.0));
        // In the order in which they were said.
        let mut ended = FuturesOrdered::<LocalBoxFuture<'static, Option<Event>>>::new();
        let mut speech = None::<(
            UnboundedSender<String>,
            LocalBoxFuture<'static, Result<(), String>>,
        )>;
        // Which answer is spoken, and how many of its sentences were.
        let (mut answer, mut said) = (0, 0);
        // The last one that is not to be spoken any more.
        let mut hushed = 0;
        // What of its first sentence was spoken before that was whole.
        let mut began = None::<String>;
        let sounds = Arc::new(Mutex::new(None::<Sounds>));
        let mut sounded = None::<Instant>;
        let mut paused = false;
        // Whether it was told that the microphone that is open listens.
        let mut shows = false;
        let mut used = None::<Instant>;
        let mut warm = None::<LocalBoxFuture<'static, ()>>;
        loop {
            // A sentence that somebody began comes before the next answer.
            let begun = ear.as_ref().is_some_and(|ear| ear.sentences.has_begun());
            // Somebody speaks, or it is not known yet what they said: she is silent, and
            // goes on if it was nothing.
            let silent = ear.as_ref().is_some_and(|ear| ear.sentences.is_voice());
            let silent = silent || !ended.is_empty();
            if silent != paused
                && let Ok(sounds) = sounds.lock()
            {
                paused = silent;
                if speech.is_some() {
                    note("speaker", if silent { "pauses" } else { "goes on" });
                }
                if let Some(sounds) = &*sounds {
                    sounds.pause(silent);
                }
            }
            let coming = async {
                match &mut ahead.coming {
                    Some(coming) => (&mut coming.answer).await,
                    None => pending().await,
                }
            };
            let speaking = async {
                match &mut speech {
                    Some((_, speech)) => speech.await,
                    None => pending().await,
                }
            };
            let warming = async {
                match &mut warm {
                    Some(warm) => warm.await,
                    None => pending().await,
                }
            };
            tokio::select! {
                down = downs.next() => match down {
                    None => return,
                    Some(Down::Open(call, held)) => {
                        speech = None;
                        match self.start(call, held) {
                            Ok(Some(open)) => {
                                (ear, shows) = (Some(open), false);
                                if used.is_none_or(|used| used.elapsed() > COLD) {
                                    warm = Some(self.warm());
                                }
                            }
                            Ok(None) => (self.tell)(Event::Over(call)),
                            Err(why) => {
                                (self.tell)(Event::Problem(why));
                                (self.tell)(Event::Over(call));
                            }
                        }
                    }
                    Some(Down::Close) => if let Some(mut open) = ear.take() {
                        let _ = self.hear(&mut open, &mut ahead, &lane, &mut ended);
                        let (call, rate) = (open.call, open.microphone.rate);
                        if let Some(samples) = open.sentences.finish() {
                            let heard = ahead.take().unwrap_or_else(|| {
                                self.ask(&lane, &samples, rate).answer
                            });
                            ended.push_back(heard.map(move |it| told(call, it)).boxed_local());
                        }
                        ahead.forget(&lane);
                        drop(open);
                        (self.tell)(Event::Listens(false));
                        ended.push_back(async move { Some(Event::Over(call)) }.boxed_local());
                    },
                    Some(Down::Stays) => if let Some(open) = &mut ear {
                        open.sound = None;
                        open.sentences.wait(crate::trial::pauses());
                    },
                    Some(Down::Drop) => if let Some(open) = ear.take() {
                        ahead.forget(&lane);
                        (self.tell)(Event::Listens(false));
                        ended.push_back(async move { Some(Event::Over(open.call)) }.boxed_local());
                    },
                    Some(Down::Say { answer: of, .. }) if of <= hushed => {}
                    Some(Down::Say { answer: of, text, done }) => {
                        if answer != of {
                            (answer, said, began) = (of, 0, None);
                        }
                        let whole = sentences(&text, done);
                        let mut next = Vec::new();
                        if said == 0 && began.is_none() {
                            began = opening(&text);
                            next.extend(began.clone());
                        }
                        for (at, sentence) in whole.iter().enumerate().skip(said) {
                            let before = began.as_deref().filter(|_| at == 0);
                            let rest = match before {
                                Some(before) => sentence.strip_prefix(before).unwrap_or_default(),
                                None => sentence,
                            };
                            if rest.contains(char::is_alphanumeric) {
                                next.push(rest.trim().to_owned());
                            }
                        }
                        for part in next.into_iter().filter(|_| !self.mute) {
                            note("sentence", &part);
                            let (say, _) = speech.get_or_insert_with(|| self.mouth(ear.as_ref(), &sounds));
                            let _ = say.unbounded_send(part);
                        }
                        said = said.max(whole.len());
                    }
                    Some(Down::Hush) => speech = None,
                },
                Some(event) = ended.next(), if !ended.is_empty() => if let Some(event) = event {
                    note("told", &format!("{event:?}"));
                    used = Some(Instant::now());
                    if matches!(event, Event::Said { .. }) {
                        // What comes of the answer before is not spoken any more.
                        (speech, hushed) = (None, answer);
                    }
                    (self.tell)(event);
                },
                heard = coming => {
                    ahead.coming = None;
                    note("transcript", &format!("{heard:?}"));
                    ahead.there = Some(heard);
                    if let Some(ear) = &mut ear {
                        ends_early(ear, &mut ahead, &mut ended);
                    }
                }
                () = lane.clears() => {}
                () = warming => warm = None,
                spoken = speaking, if !begun && !silent => {
                    speech = None;
                    if let Err(why) = spoken {
                        (self.tell)(Event::Problem(why));
                    }
                }
                () = tokio::time::sleep(TICK), if ear.is_some() => {
                    let now = Instant::now();
                    let level = sounds.lock().ok().and_then(|it| it.as_ref().map(Sounds::held));
                    if speech.is_some() && level.is_some_and(|held| held > 0) {
                        sounded = Some(now);
                    }
                    let hears = self.barge_in || ear.as_ref().is_some_and(|ear| ear.cancels.is_some());
                    let deaf = !hears && sounded.is_some_and(|at| now < at + RINGS);
                    let Some(open) = &mut ear else { continue };
                    if deaf {
                        let _ = open.microphone.take(usize::MAX);
                        open.rest.clear();
                        open.sentences.deafen();
                        ahead.forget(&lane);
                    } else if let Err(why) = self.hear(open, &mut ahead, &lane, &mut ended) {
                        let call = open.call;
                        ear = None;
                        ahead.forget(&lane);
                        (self.tell)(Event::Problem(why));
                        (self.tell)(Event::Listens(false));
                        ended.push_back(async move { Some(Event::Over(call)) }.boxed_local());
                    } else if open.begun && !std::mem::replace(&mut shows, true) {
                        // Only now is anything kept of what is said.
                        (self.tell)(Event::Listens(true));
                    } else if open.sound.is_some_and(|sound| sound.elapsed() > LOST) {
                        open.sound = None;
                        (self.tell)(Event::Quiet(open.call));
                    }
                }
            }
        }
    }

    /// Has both services load their models while the person begins to speak. What goes
    /// wrong is told once it matters.
    fn warm(&self) -> LocalBoxFuture<'static, ()> {
        let hears = self.warms.0.then(|| {
            let silence = vec![0; RATE as usize / 2];
            transcribe(&self.stt, &self.hears, &silence, RATE)
        });
        let request = self.voice.says("Yes.");
        let speaks = self
            .warms
            .1
            .then(|| self.tts.stream(request).ok())
            .flatten();
        let hears = async move {
            if let Some(hears) = hears {
                let _ = hears.await;
            }
        };
        let speaks = async move {
            if let Some(mut speaks) = speaks {
                while speaks.next().await.is_some() {}
            }
        };
        async move {
            futures::join!(hears, speaks);
            note("warm", "");
        }
        .boxed_local()
    }

    /// Something to speak with, whose level is then in `sounds`.
    fn mouth(
        &self,
        ear: Option<&Ear>,
        sounds: &Arc<Mutex<Option<Sounds>>>,
    ) -> (
        UnboundedSender<String>,
        LocalBoxFuture<'static, Result<(), String>>,
    ) {
        let (say, texts) = unbounded();
        let (tts, voice, speaks) = (self.tts.clone(), self.voice.clone(), self.speaks.clone());
        let (speaker, sounds) = (self.devices.speaker.clone(), sounds.clone());
        let lent = ear.and_then(|ear| ear.cancels.as_ref()?.speaker.clone());
        let open = move || -> Result<Lent, String> {
            let speaker = match lent {
                Some(speaker) => speaker,
                None => Rc::new(speaker()?),
            };
            if let Ok(mut sounds) = sounds.lock() {
                *sounds = Some(speaker.sounds());
            }
            Ok(Lent(speaker))
        };
        (say, speak(tts, voice, speaks, open, texts).boxed_local())
    }

    fn ask(&self, lane: &Lane, samples: &[i16], rate: u32) -> Asked<Result<String, String>> {
        lane.ask(transcribe(&self.stt, &self.hears, samples, rate))
    }

    /// Takes what the microphone holds, and does what it says of the sentence.
    fn hear(
        &self,
        ear: &mut Ear,
        ahead: &mut Ahead,
        lane: &Lane,
        ended: &mut FuturesOrdered<LocalBoxFuture<'static, Option<Event>>>,
    ) -> Result<(), String> {
        let (rate, call) = (ear.microphone.rate, ear.call);
        let taken = ear.microphone.take(usize::MAX)?;
        ear.begun |= !taken.is_empty();
        ear.rest.extend(ear.low_pass.pass(&taken));
        let size = (rate * FRAME_MS / 1_000).max(1) as usize;
        let whole = ear.rest.len() / size * size;
        let frames: Vec<i16> = ear.rest.drain(..whole).collect();
        for frame in frames.chunks_exact(size) {
            let cut = ear.sentences.hear(frame);
            if ear.sound.is_some() && ear.sentences.is_loud() {
                ear.sound = Some(Instant::now());
            }
            let Some(cut) = cut else {
                continue;
            };
            let samples = match cut {
                Cut::Begins | Cut::Noise => {
                    note("cut", &format!("{cut:?}"));
                    continue;
                }
                Cut::Look(samples) => {
                    note("cut", "Look");
                    ahead.forget(lane);
                    ahead.coming = Some(self.ask(lane, &samples, rate));
                    continue;
                }
                Cut::GoesOn => {
                    note("cut", "GoesOn");
                    ahead.forget(lane);
                    continue;
                }
                Cut::MayEnd => {
                    note("cut", "MayEnd");
                    ahead.may_end = true;
                    ends_early(ear, ahead, ended);
                    continue;
                }
                Cut::Ends(samples) => samples,
            };
            note("cut", "Ends");
            let heard = ahead.take();
            let heard = heard.unwrap_or_else(|| self.ask(lane, &samples, rate).answer);
            ended.push_back(heard.map(move |it| told(call, it)).boxed_local());
        }
        Ok(())
    }
}

/// Ends the sentence before the longest pause, if it was quiet for long enough and its
/// transcript is there and ends as a sentence does.
fn ends_early(
    ear: &mut Ear,
    ahead: &mut Ahead,
    ended: &mut FuturesOrdered<LocalBoxFuture<'static, Option<Event>>>,
) {
    let whole = matches!(&ahead.there, Some(Ok(text)) if is_whole(text));
    if !ahead.may_end || !whole {
        return;
    }
    if let Some(heard) = ahead.take() {
        note("cut", "EndsEarly");
        let call = ear.call;
        ended.push_back(heard.map(move |it| told(call, it)).boxed_local());
        ear.sentences.sent();
    }
}

#[cfg(test)]
mod tests;
