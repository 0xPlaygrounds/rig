//! Talking to 33 with no live model: a scripted HTTP client stands for both
//! services and queues of samples for the devices.
use std::time::Instant;

use crate::plugin::Talk as How;
use std::collections::VecDeque;
use std::sync::Arc;

use super::*;
use crate::audio::{Device, Shared};
use crate::pipeline::Devices;
use rig_basics::orchestrator::Spoken;
use rig_harness::companion::{Companion, Partner, Reply, Words};
use rig_harness::rig_core::http_client::{
    Bytes, DynHttpClient, Error, HttpClientExt, Request, RequestBody, Response, ResponseBody,
};
use rig_harness::rig_core::wasm_compat::WasmCompatSend;
use rig_harness_test_support::{Collected, collect, hold_turn_calls, scratch_home};

const OPENAI: &str = "https://api.openai.com/v1";
const LOCAL: &str = "http://localhost:8000/v1";
const KEY: &str = "Bearer sk-openai";

/// Hears `heard` in any audio, speaks 20 ms of any text, and keeps each
/// request's address, `Authorization` and body.
#[derive(Clone)]
struct Services {
    heard: &'static str,
    /// What comes of each upload in turn, and after how long, in place of that.
    /// None is no transcript.
    script: Arc<Mutex<VecDeque<(u64, Option<String>)>>>,
    asked: Arc<Mutex<Vec<(String, Option<String>, String)>>>,
}

impl HttpClientExt for Services {
    fn send(
        &self,
        request: Request<RequestBody>,
    ) -> impl Future<Output = Result<Response<ResponseBody>, Error>> + WasmCompatSend + 'static
    {
        let key = request.headers().get("authorization");
        let key = key.and_then(|key| Some(key.to_str().ok()?.to_owned()));
        let body = match request.body() {
            RequestBody::Bytes(body) => body.clone(),
            RequestBody::Multipart(form) => form.encode().1,
        };
        let body = String::from_utf8_lossy(&body).into_owned();
        let url = request.uri().to_string();
        let mut wait = 0;
        let answer = match url.ends_with("/audio/transcriptions") {
            true => {
                let script = self.script.lock().ok().and_then(|mut it| it.pop_front());
                let (after, text) = script.unwrap_or((0, Some(self.heard.to_owned())));
                wait = after;
                let answer = text.map(|text| json!({"text": text}).to_string().into());
                answer.unwrap_or(Bytes::from_static(b"no transcript"))
            }
            false => Bytes::from_static(&[1; 960]),
        };
        if let Ok(mut asked) = self.asked.lock() {
            asked.push((url, key, body));
        }
        async move {
            if wait > 0 {
                tokio::time::sleep(Duration::from_millis(wait)).await;
            }
            Ok(Response::new(ResponseBody::Complete(answer)))
        }
    }
}

/// Voice on through `services`, with 33 there.
struct Talk {
    app: App,
    wakes: Receiver<()>,
    me: Entity,
    services: Services,
    speaker: Arc<Mutex<Shared>>,
    microphone: Arc<Mutex<std::sync::Weak<Mutex<Shared>>>>,
}

fn table<T: serde::de::DeserializeOwned>(fields: Value) -> T {
    serde_json::from_value(fields).expect("a settings table")
}

/// `stt` and `tts` as the settings' tables, and a voice key pressed `name`d.
fn talk(name: &str, heard: &'static str, stt: Value, tts: Value) -> Talk {
    let (mut app, wakes) = open(&MemoryStore::default(), true, true);
    let me = orchestrator::find(app.world_mut()).expect("33");
    let home = scratch_home(name);
    let keys = home.root().join("auth/keys");
    std::fs::create_dir_all(&keys).expect("a home");
    std::fs::write(keys.join("openai.json"), r#"{"key":"sk-openai"}"#).expect("a key");
    let services = Services {
        heard,
        script: Arc::default(),
        asked: Arc::default(),
    };
    let mut models = app.world_mut().resource_mut::<Models>();
    let http = services.clone();
    models
        .0
        .wrap_http(move |_| DynHttpClient::new(http.clone()));
    let speaker = Arc::default();
    let played = Arc::clone(&speaker);
    let microphone = Arc::new(Mutex::new(std::sync::Weak::new()));
    let opened = microphone.clone();
    app.insert_resource(Devices {
        microphone: Arc::new(move || {
            let shared = Arc::new(Mutex::new(Shared::default()));
            if let Ok(mut shared) = shared.lock() {
                shared.samples.extend([1000; 4800]);
            }
            if let Ok(mut device) = opened.lock() {
                *device = Arc::downgrade(&shared);
            }
            Ok(Device::pretend(48_000, &shared))
        }),
        speaker: Arc::new(move || Ok(Device::pretend(48_000, &played))),
    })
    .insert_resource(Live::default())
    .insert_resource(RigHome(home))
    .insert_resource(VoiceSettings {
        provider: Some("pipeline".into()),
        stt: table(stt),
        tts: table(tts),
        ..VoiceSettings::default()
    })
    .init_resource::<VoiceTuning>()
    .add_systems(
        Update,
        reconcile.after(crate::pipeline::turn).after(AgentLoop),
    );
    collect::<Notice>(&mut app);
    app.world_mut().resource_mut::<VoiceWanted>().open = true;
    app.update();
    Talk {
        app,
        wakes,
        me,
        services,
        microphone,
        speaker,
    }
}

impl Talk {
    fn press(&mut self) {
        self.app.world_mut().resource_mut::<Pipeline>().press(false);
    }

    fn until(&mut self, done: impl Fn(&World) -> bool) {
        run_until(&mut self.app, &self.wakes, done);
    }

    /// Records and sends what is heard.
    fn speak(&mut self) {
        self.press();
        self.until(|world| world.resource::<Pipeline>().doing == Doing::Recording);
        self.press();
    }

    /// The bodies asked of the speech service.
    fn spoken(&self) -> Vec<String> {
        let asked = self.services.asked.lock().map(|asked| asked.clone());
        let asked = asked.unwrap_or_default().into_iter();
        let speech = asked.filter(|(url, ..)| url.ends_with("/audio/speech"));
        let input = |body: String| {
            let body = serde_json::from_str::<Value>(&body).ok()?;
            Some(body.get("input")?.as_str()?.to_owned())
        };
        speech.filter_map(|(.., body)| input(body)).collect()
    }

    /// Waits until as many sentences as `said` were asked for: these.
    #[track_caller]
    fn says(&mut self, said: &[&str]) {
        for _ in 0..300 {
            if self.spoken().len() >= said.len() {
                break;
            }
            self.app.update();
            self.wakes.recv_timeout(Duration::from_millis(100)).ok();
        }
        assert_eq!(self.spoken(), said);
    }

    /// 33's model call says `text`, still at it.
    fn streams(&mut self, text: &str) {
        let world = self.app.world_mut();
        let call = world
            .query_filtered::<Entity, With<TurnCall>>()
            .single(world);
        world.write_message(StreamDelta {
            effect: call.expect("one model call"),
            agent: Some(self.me),
            event: StreamEvent::Text {
                part: Part::new(0),
                text: text.into(),
            },
        });
        self.app.update();
    }

    fn said(&self) -> String {
        let said = tools::conversation(self.app.world(), self.me);
        said.iter()
            .map(|(who, text)| format!("{who}: {text}\n"))
            .collect()
    }

    fn notices(&self) -> String {
        format!("{:?}", self.app.world().resource::<Collected<Notice>>().0)
    }

    /// 33's prompt sections about voice.
    fn told(&mut self) -> usize {
        let world = self.app.world_mut();
        let mut sections = world.query::<&PromptSection>();
        sections
            .iter(world)
            .filter(|section| section.tag == "voice")
            .count()
    }
}

/// A turn of 33 that what was heard started, its model call held open.
fn answering(name: &str) -> Talk {
    let mut talk = talk(name, "how is it", json!({}), json!({}));
    talk.app
        .add_systems(AgentPass, hold_turn_calls.in_set(Stage::Gate));
    talk.speak();
    let me = talk.me;
    talk.until(|world| world.get::<ActiveTurn>(me).is_some());
    talk
}

#[test]
fn putting_away_the_window_drops_the_recording_device() {
    let mut talk = talk("put-away", "not sent", json!({}), json!({}));
    talk.press();
    talk.until(|world| world.resource::<Pipeline>().doing == Doing::Recording);
    let mic = talk.microphone.lock().expect("microphone").clone();
    assert!(mic.upgrade().is_some());
    talk.app
        .world_mut()
        .trigger(rig_tui::WindowPresence::Closed);
    talk.until(|_| mic.upgrade().is_none());
    assert!(!talk.app.world().resource::<VoiceWanted>().open);
    assert!(talk.services.asked.lock().expect("services").is_empty());
}

#[test]
fn closing_the_only_view_also_disarms_a_picked_agent() {
    let mut talk = talk("picked-hidden", "not sent", json!({}), json!({}));
    talk.pick(Some("a"));
    talk.press();
    talk.until(|world| world.resource::<Pipeline>().doing == Doing::Recording);
    talk.app
        .world_mut()
        .trigger(rig_tui::WindowPresence::Closed);
    talk.app.update();
    talk.app
        .world_mut()
        .trigger(rig_tui::WindowPresence::Shown(Instant::now()));
    talk.app.update();
    let pipeline = talk.app.world().resource::<Pipeline>();
    assert!(!pipeline.is_open());
    assert!(!pipeline.wanted);
}

#[test]
fn only_a_fresh_press_can_record_after_reopening() {
    use rig_tui::WindowPresence;
    let mut talk = talk("reopen", "not sent", json!({}), json!({}));
    talk.app.add_systems(Update, follow_key.before(reconcile));
    talk.app.world_mut().trigger(WindowPresence::Closed);
    talk.app.update();
    talk.app.world_mut().resource_mut::<VoiceWanted>().open = true;
    talk.app
        .world_mut()
        .write_message(TalkKey::Down(Instant::now()));
    talk.app.update();
    assert!(!talk.app.world().resource::<VoiceWanted>().open);
    talk.app
        .world_mut()
        .write_message(TalkKey::Down(Instant::now()));
    talk.app
        .world_mut()
        .trigger(WindowPresence::Shown(Instant::now()));
    talk.app
        .world_mut()
        .write_message(TalkKey::Up(Instant::now()));
    talk.app.update();
    assert!(!talk.app.world().resource::<VoiceWanted>().open);
    assert!(!talk.app.world().resource::<Pipeline>().records_now());
    talk.app
        .world_mut()
        .write_message(TalkKey::Down(Instant::now()));
    talk.until(|world| world.resource::<Pipeline>().doing == Doing::Recording);
}

#[test]
fn what_is_heard_is_the_users_message_and_the_answer_is_spoken() {
    let mut talk = talk("pipeline-heard", " how is it ", json!({}), json!({}));
    assert_eq!(talk.told(), 1);
    talk.speak();
    talk.says(&["typed answer"]);
    assert_eq!(talk.said(), "User: how is it\nAgent: typed answer\n");
    let asked = talk
        .services
        .asked
        .lock()
        .map(|asked| asked.clone())
        .unwrap_or_default();
    let [(heard, key, wav), (said, other, body)] = asked.as_slice() else {
        panic!("{asked:?}");
    };
    assert_eq!(*heard, format!("{OPENAI}/audio/transcriptions"));
    assert_eq!(*said, format!("{OPENAI}/audio/speech"));
    assert_eq!((key.as_deref(), other.as_deref()), (Some(KEY), Some(KEY)));
    assert!(
        wav.contains("gpt-4o-transcribe") && wav.contains("RIFF"),
        "{wav}"
    );
    for part in ["gpt-4o-mini-tts", "marin", "\"pcm\""] {
        assert!(body.contains(part), "{body}");
    }
    // Twice the samples: from 24 to 48 kHz.
    let speaker = talk.speaker.clone();
    talk.until(|_| speaker.lock().is_ok_and(|held| held.samples.len() == 960));

    talk.app.world_mut().resource_mut::<VoiceWanted>().open = false;
    talk.app.update();
    assert_eq!(talk.told(), 0);
    assert!(!talk.app.world().resource::<Pipeline>().is_open());
}

#[test]
fn sentences_are_said_in_order_before_the_answer_ends_and_without_markdown() {
    let mut talk = answering("pipeline-stream");
    talk.streams("It is **green**. All of");
    talk.says(&["It is green."]);
    // The speaker still holds the first one.
    talk.streams(" it. See [the log](https://ci.example/1).\n```\nlet x = 1. Y;\n```\nNe");
    talk.says(&["It is green.", "All of it.", "See the log."]);
    assert!(talk.app.world().get::<ActiveTurn>(talk.me).is_some());
}

#[test]
fn a_reply_made_anew_is_not_said_twice_over() {
    let mut talk = answering("pipeline-retry");
    talk.streams("The build succeeded");
    let world = talk.app.world_mut();
    let mut calls = world.query_filtered::<Entity, With<TurnCall>>();
    let failed = calls.single(world).expect("one model call");
    let again = world.spawn_empty().id();
    world.entity_mut(failed).insert(SupersededBy(again));
    for text in [" so far", ". Next"] {
        talk.streams(text);
    }
    talk.app.update();
    assert_eq!(talk.spoken(), Vec::<String>::new());
}

#[test]
fn a_late_failure_does_not_end_a_later_recording() {
    let mut talk = talk("pipeline-late", "how is it", json!({}), json!({}));
    let opened = std::sync::atomic::AtomicBool::new(false);
    let (failed, first) = std::sync::mpsc::channel();
    let good = talk.app.world().resource::<Devices>().clone();
    let microphone = good.microphone.clone();
    let flaky = Devices {
        microphone: Arc::new(move || {
            match opened.swap(true, std::sync::atomic::Ordering::Relaxed) {
                false => {
                    failed.send(()).expect("first attempt");
                    Err("busy".to_owned())
                }
                true => microphone(),
            }
        }),
        ..good
    };
    // Opened anew, for the devices to be taken up.
    talk.app.insert_resource(flaky);
    for open in [false, true] {
        talk.app.world_mut().resource_mut::<VoiceWanted>().open = open;
        talk.app.update();
    }
    // The first cannot record, which is only heard of after the second began.
    talk.press();
    first
        .recv_timeout(std::time::Duration::from_secs(3))
        .expect("first open");
    talk.press();
    talk.press();
    talk.until(|world| world.resource::<Pipeline>().doing == Doing::Recording);
    talk.press();
    talk.says(&["typed answer"]);
}

#[test]
fn what_the_upload_cannot_hold_is_filtered_out() {
    let mut talk = talk("pipeline-filter", "how is it", json!({}), json!({}));
    let devices = talk.app.world().resource::<Devices>().clone();
    // 18 kHz, which would sound at 6 kHz in the 24 kHz upload.
    let whistling = Devices {
        microphone: Arc::new(|| {
            let shared = Arc::new(Mutex::new(Shared::default()));
            if let Ok(mut shared) = shared.lock() {
                let turn = |i: u16| f32::from(i) * std::f32::consts::TAU * 18.0 / 48.0;
                let tone = (0..4800).map(|i| (turn(i).sin() * 1000.0) as i16);
                shared.samples.extend(tone);
            }
            Ok(Device::pretend(48_000, &shared))
        }),
        ..devices
    };
    // Opened anew, for the devices to be taken up.
    talk.app.insert_resource(whistling);
    for open in [false, true] {
        talk.app.world_mut().resource_mut::<VoiceWanted>().open = open;
        talk.app.update();
    }
    talk.speak();
    talk.says(&["typed answer"]);
    let asked = talk.services.asked.lock().map(|asked| asked.clone());
    let asked = asked.unwrap_or_default();
    let (.., wav) = asked.first().expect("an upload");
    // 2,400 samples of two bytes, silent but for the tone's start.
    let silent = wav.matches('\0').count();
    assert!(silent > 4_500, "{silent}");
}

#[test]
fn stopping_33_stops_the_speech() {
    let mut talk = answering("pipeline-stop");
    talk.streams("One. Two");
    talk.says(&["One."]);
    talk.until(|world| world.resource::<Pipeline>().doing == Doing::Speaking);
    let me = talk.me;
    talk.app.world_mut().trigger(StopTurn::new(me));
    // The speaker never plays what it holds, so only the stop ends this.
    talk.until(|world| world.resource::<Pipeline>().doing == Doing::Nothing);
    assert_eq!(talk.spoken(), ["One."]);
}

#[test]
fn recording_stops_the_speech() {
    let mut talk = answering("pipeline-record");
    talk.streams("One. Two");
    talk.says(&["One."]);
    talk.press();
    talk.until(|world| world.resource::<Pipeline>().doing == Doing::Recording);
    talk.streams(" is more. Three");
    assert_eq!(talk.spoken(), ["One."]);
}

#[test]
fn an_empty_transcript_sends_nothing() {
    let mut talk = talk("pipeline-empty", " \n", json!({}), json!({}));
    talk.speak();
    talk.until(|world| {
        let notices = &world.resource::<Collected<Notice>>().0;
        notices
            .iter()
            .any(|notice| notice.text.contains("heard nothing"))
    });
    talk.app.update();
    assert_eq!(talk.said(), "");
    assert!(talk.app.world().get::<ActiveTurn>(talk.me).is_none());
}

#[test]
fn a_typed_message_is_answered_but_not_spoken() {
    let mut talk = talk("pipeline-typed", "how is it", json!({}), json!({}));
    let typed = Deliver::new(talk.me, "typed words", DeliveryMode::Steer);
    talk.app.world_mut().trigger(typed);
    let me = talk.me;
    talk.until(|world| tools::conversation(world, me).len() == 2);
    // The next answer is spoken, and nothing was before it.
    talk.speak();
    talk.says(&["typed again"]);
}

#[test]
fn news_is_spoken_until_the_user_types() {
    let mut talk = talk("pipeline-news", "have it built", json!({}), json!({}));
    talk.speak();
    talk.says(&["typed answer"]);
    let work = json!({"agent": 1, "text": "build it"});
    call(talk.app.world_mut(), "send_prompt", &work);
    talk.says(&["typed answer", "typed again"]);
    assert!(talk.said().contains("compiled cleanly"), "{}", talk.said());

    let typed = Deliver::new(talk.me, "typed words", DeliveryMode::Steer);
    talk.app.world_mut().trigger(typed);
    let me = talk.me;
    talk.until(|world| {
        let said = tools::conversation(world, me);
        said.iter().any(|(_, text)| text.contains("typed third"))
    });
    // Speaking turns it on again, and the typed one's answer was not said.
    talk.speak();
    talk.says(&["typed answer", "typed again", "typed last"]);
}

#[test]
fn an_interrupt_leaves_the_next_answer_spoken() {
    let mut talk = talk("pipeline-next", "how is it", json!({}), json!({}));
    talk.speak();
    talk.says(&["typed answer"]);
    let me = talk.me;
    talk.app.world_mut().trigger(StopTurn::new(me));
    let news = Deliver::new(me, "agent news", DeliveryMode::Steer);
    let news = news.with_author(Author::plugin(orchestrator::NAME));
    talk.app.world_mut().trigger(news);
    talk.says(&["typed answer", "typed again"]);
}

#[test]
fn the_openai_key_goes_to_openai_alone() {
    let local = json!({"base_url": LOCAL, "model": "kokoro", "voice": "af_heart"});
    let mut mixed = talk("pipeline-mixed", "how is it", json!({}), local);
    mixed.speak();
    mixed.says(&["typed answer"]);
    // A key the table names is sent. Cargo sets this variable for a test.
    let named = json!({"base_url": LOCAL, "model": "base", "key_env": "CARGO_PKG_NAME"});
    let lookalike = "https://api.openai.com@evil.example/v1";
    let other = json!({"base_url": lookalike, "model": "m", "voice": "v"});
    let mut other = talk("pipeline-other", "how is it", named, other);
    other.speak();
    other.says(&["typed answer"]);
    let keys = |talk: &Talk| {
        let asked = talk.services.asked.lock().map(|asked| asked.clone());
        let keys = asked.unwrap_or_default().into_iter().map(|(_, key, _)| key);
        keys.collect::<Vec<_>>()
    };
    assert_eq!(keys(&mixed), [Some(KEY.to_owned()), None]);
    assert_eq!(keys(&other), [Some("Bearer rig-voice".to_owned()), None]);
}

#[test]
fn configured_speed_is_sent_to_the_speech_service() {
    let plain = json!({"base_url": LOCAL, "model": "kokoro", "voice": "af_bella"});
    let brisk = json!({"base_url": LOCAL, "model": "kokoro", "voice": "af_bella", "speed": 1.35});
    for (name, tts, sent) in [
        ("pipeline-brisk", brisk, 1.35),
        ("pipeline-plain", plain, 1.0),
    ] {
        let mut talk = talk(name, "how is it", json!({}), tts);
        talk.speak();
        talk.says(&["typed answer"]);
        let asked = talk.services.asked.lock().expect("services");
        let (.., body) = asked.last().expect("speech");
        let body: Value = serde_json::from_str(body).expect("a body");
        let got = body.get("speed").and_then(Value::as_f64).expect("a speed");
        assert!((got - sent).abs() < 1e-6, "{name}: {got}");
        let rate = body.get("sample_rate").and_then(Value::as_u64);
        assert_eq!(rate, Some(24_000), "Piper has another of its own");
    }
}

#[test]
fn unusable_settings_are_refused_by_name() {
    let cases = [
        (
            json!({"base_url": "localhost:8000"}),
            json!({}),
            "voice.stt.base_url",
        ),
        (json!({"base_url": LOCAL}), json!({}), "voice.stt.model"),
        (json!({}), json!({"base_url": LOCAL}), "voice.tts.model"),
        (
            json!({}),
            json!({"base_url": LOCAL, "model": "kokoro"}),
            "voice.tts.voice",
        ),
        (
            json!({}),
            json!({"key_env": "RIG_VOICE_UNSET"}),
            "voice.tts.key_env",
        ),
    ];
    for (stt, tts, name) in cases {
        let mut talk = talk("pipeline-refused", "", stt, tts);
        talk.app.update();
        assert!(talk.notices().contains(name), "{name}: {}", talk.notices());
        assert!(!talk.app.world().resource::<VoiceWanted>().open, "{name}");
        assert_eq!(talk.told(), 0, "{name}");
    }
}

#[test]
fn a_held_key_listens_while_it_is_down_and_a_short_press_opens_nothing() {
    let now = Instant::now();
    let later = |ms| now + Duration::from_millis(ms);
    let mut pipeline = Pipeline::default();
    let mut after = |key| (pipeline.follow(key, How::Hold), pipeline.records_now());
    assert_eq!(after(TalkKey::Down(now)), (false, true), "at once");
    assert_eq!(after(TalkKey::Up(later(1_500))), (false, false), "held");
    assert_eq!(after(TalkKey::Down(later(2_000))), (false, true));
    assert_eq!(
        after(TalkKey::Up(later(2_100))),
        (true, false),
        "and it is said to hold it"
    );
    assert_eq!(
        after(TalkKey::Up(later(2_200))),
        (false, false),
        "one too many"
    );

    // What was opened on purpose stays open until a press, which needs no hint.
    pipeline.press(false);
    let mut after = |key| (pipeline.follow(key, How::Hold), pipeline.records_now());
    assert_eq!(after(TalkKey::Down(later(3_000))), (false, true));
    assert_eq!(after(TalkKey::Up(later(3_100))), (false, false));
}

#[test]
fn a_key_that_toggles_records_until_the_next_press() {
    let now = Instant::now();
    let later = |ms| now + Duration::from_millis(ms);
    let mut pipeline = Pipeline::default();
    let mut after = |key| {
        assert!(!pipeline.follow(key, How::Toggle));
        pipeline.records_now()
    };
    assert!(after(TalkKey::Down(now)));
    assert!(!after(TalkKey::Up(later(1_500))), "held");
    assert!(after(TalkKey::Down(later(2_000))));
    assert!(after(TalkKey::Up(later(2_100))), "tapped");
    assert!(!after(TalkKey::Down(later(9_000))));
    assert!(!after(TalkKey::Up(later(9_900))), "this press ended it");
}

fn partner(name: &str) -> Partner {
    let name = name.to_owned();
    Partner {
        agent: name.clone(),
        name,
        ..Partner::default()
    }
}

impl Talk {
    fn pick(&mut self, name: Option<&str>) {
        let mut companion = self.app.world_mut().resource_mut::<Companion>();
        companion.pick(name.map(partner));
        self.app.update();
    }

    /// The words that wait for an answer, once there are as many as `count`.
    fn words(&mut self, count: usize) -> Vec<(Entity, String)> {
        for _ in 0..300 {
            let world = self.app.world_mut();
            let mut words = world.query::<(Entity, &Words)>();
            let words = words.iter(world).map(|(at, it)| (at, it.to.agent.clone()));
            let words: Vec<_> = words.collect();
            if words.len() >= count {
                return words;
            }
            self.app.update();
            self.wakes.recv_timeout(Duration::from_millis(100)).ok();
        }
        panic!("no words");
    }

    fn answers(&mut self, words: Entity, reply: Reply) {
        self.app.world_mut().entity_mut(words).insert(reply);
        self.app.update();
    }
}

#[test]
fn a_picked_agent_gets_the_words_and_its_answer_is_spoken() {
    let mut talk = talk("pipeline-picked", "how is it", json!({}), json!({}));
    talk.pick(Some("a"));
    talk.speak();
    let words = talk.words(1);
    let [(words, to)] = words.as_slice() else {
        panic!("{words:?}");
    };
    assert_eq!(to, "a");
    // 33 hears nothing of it, and its own answers are not spoken.
    assert_eq!(talk.said(), "");
    let typed = Deliver::new(talk.me, "typed words", DeliveryMode::Steer);
    talk.app.world_mut().trigger(typed);
    let me = talk.me;
    talk.until(|world| tools::conversation(world, me).len() == 2);
    talk.answers(*words, Reply::Saying("It is **green**. All".into()));
    talk.says(&["It is green."]);
    talk.answers(*words, Reply::Said("It is **green**. All of it".into()));
    talk.says(&["It is green.", "All of it"]);
}

/// Whoever is picked by then: the person spoke to the one before.
#[test]
fn what_is_still_being_heard_goes_to_whom_the_person_began_to_speak_to() {
    let mut talk = talk("pipeline-turned", "how is it", json!({}), json!({}));
    talk.pick(Some("a"));
    talk.press();
    talk.until(|world| world.resource::<Pipeline>().doing == Doing::Recording);
    talk.pick(Some("b"));
    talk.press();
    let first = talk.words(1);
    assert_eq!(first.iter().map(|(_, to)| to).collect::<Vec<_>>(), ["a"]);
    talk.speak();
    let to: Vec<_> = talk.words(2).into_iter().map(|(_, to)| to).collect();
    assert!(to.contains(&"b".to_owned()), "{to:?}");
    assert_eq!(talk.said(), "");
}

#[test]
fn turning_away_stops_the_speech_and_the_rest_is_not_said() {
    let mut talk = talk("pipeline-away", "how is it", json!({}), json!({}));
    talk.pick(Some("a"));
    talk.speak();
    let words = talk.words(1);
    let (words, _) = words.first().expect("words");
    talk.answers(*words, Reply::Saying("One. Two".into()));
    talk.says(&["One."]);
    talk.until(|world| world.resource::<Pipeline>().doing == Doing::Speaking);
    talk.pick(Some("b"));
    // The speaker never plays what it holds, so only this ends it.
    talk.until(|world| world.resource::<Pipeline>().doing == Doing::Nothing);
    talk.answers(*words, Reply::Said("One. Two".into()));
    assert_eq!(talk.spoken(), ["One."]);
}

/// 33's live call listens all the time, so going back to it must not open it.
/// What the person said before that is finished.
#[test]
fn back_at_33_with_a_live_model_the_microphone_waits_for_the_key() {
    let mut talk = talk("pipeline-back", "how is it", json!({}), json!({}));
    talk.pick(Some("a"));
    talk.app
        .world_mut()
        .resource_mut::<VoiceSettings>()
        .provider = None;
    talk.press();
    talk.until(|world| world.resource::<Pipeline>().doing == Doing::Recording);
    talk.pick(None);
    let words = talk.words(1);
    assert_eq!(words.iter().map(|(_, to)| to).collect::<Vec<_>>(), ["a"]);
    talk.until(|world| !world.resource::<Pipeline>().is_open());
    assert_eq!(talk.said(), "");
    let world = talk.app.world();
    assert!(!world.resource::<VoiceWanted>().open);
    assert!(world.resource::<Live>().session.is_none());
}

/// What a recording comes to.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Ends {
    /// Words, after as many milliseconds.
    Heard(u64),
    /// The speech service has no transcript, after as many.
    Lost(u64),
    /// The microphone had nothing.
    Empty,
    /// The microphone cannot be opened.
    Deaf,
}

impl Talk {
    /// Opens it anew with a microphone for each of what is put in here.
    fn microphones(&mut self) -> Arc<Mutex<VecDeque<Ends>>> {
        let microphones: Arc<Mutex<VecDeque<Ends>>> = Arc::default();
        let opens = Arc::clone(&microphones);
        let devices = self.app.world().resource::<Devices>().clone();
        self.app.insert_resource(Devices {
            microphone: Arc::new(move || {
                let next = opens.lock().ok().and_then(|mut all| all.pop_front());
                let samples: &[i16] = match next {
                    Some(Ends::Deaf) | None => return Err("busy".to_owned()),
                    Some(Ends::Empty) => &[],
                    Some(_) => &[1000; 4800],
                };
                let shared = Arc::new(Mutex::new(Shared::default()));
                if let Ok(mut shared) = shared.lock() {
                    shared.samples.extend(samples);
                }
                Ok(Device::pretend(48_000, &shared))
            }),
            ..devices
        });
        for open in [false, true] {
            self.app.world_mut().resource_mut::<VoiceWanted>().open = open;
            self.app.update();
        }
        microphones
    }
}

/// Speaks once for each of `recordings`, to the agent of its name or to 33, and
/// waits for none to end before the next. Each has words of its own. Returns
/// them by whom they reached, and what the person was told.
fn speaks_to(
    name: &str,
    recordings: &[(Option<&str>, Ends)],
) -> (Vec<(Option<String>, String)>, String) {
    let mut talk = talk(name, "nothing of it", json!({}), json!({}));
    let microphones = talk.microphones();
    let mut count = 0;
    for (at, (to, ends)) in recordings.iter().enumerate() {
        if let Ok(mut all) = microphones.lock() {
            all.push_back(*ends);
        }
        let heard = match *ends {
            Ends::Heard(after) => Some((after, Some(format!("words {at}.")))),
            Ends::Lost(after) => Some((after, None)),
            Ends::Empty | Ends::Deaf => None,
        };
        count += usize::from(matches!(ends, Ends::Heard(_)));
        if let Ok(mut script) = talk.services.script.lock() {
            script.extend(heard);
        }
        talk.pick(*to);
        // Let the device start, not the transcription finish. Releasing before
        // the device opens now cancels the recording.
        if matches!(ends, Ends::Deaf) {
            talk.press();
            talk.until(|world| !world.resource::<Pipeline>().records_now());
        } else {
            talk.speak();
            talk.until(|world| world.resource::<Pipeline>().doing != Doing::Recording);
        }
    }
    talk.pick(Some("somebody else"));
    let mut reached = Vec::new();
    for _ in 0..600 {
        talk.app.update();
        talk.wakes.recv_timeout(Duration::from_millis(20)).ok();
        let world = talk.app.world_mut();
        let mut words = world.query::<&Words>();
        let words = words.iter(world);
        let words = words.map(|it| (Some(it.to.agent.clone()), it.text.clone()));
        reached = words.collect();
        let said = talk.said();
        let to_33 = said.lines().filter_map(|line| line.strip_prefix("User: "));
        reached.extend(to_33.map(|text| (None, text.to_owned())));
        if reached.len() >= count && talk.app.world().resource::<Pipeline>().ended() {
            break;
        }
    }
    (reached, talk.notices())
}

fn arrived(recordings: &[(Option<&str>, Ends)]) -> Vec<(Option<String>, String)> {
    let all = recordings.iter().enumerate();
    let heard = all.filter(|(_, (_, ends))| matches!(ends, Ends::Heard(_)));
    heard
        .map(|(at, (to, _))| (to.map(str::to_owned), format!("words {at}.")))
        .collect()
}

/// The second has nothing to wait for, so it ends first.
#[test]
fn an_empty_or_failed_recording_takes_nothing_from_the_one_before() {
    for ends in [Ends::Empty, Ends::Deaf, Ends::Lost(0)] {
        for second in [None, Some("b"), Some("a")] {
            let all = [(Some("a"), Ends::Heard(150)), (second, ends)];
            let (reached, _) = speaks_to("pipeline-empties", &all);
            assert_eq!(reached, arrived(&all), "{all:?}");
        }
    }
    let lost = [(Some("a"), Ends::Lost(0)), (None, Ends::Empty)];
    let (reached, told) = speaks_to("pipeline-empties", &lost);
    assert_eq!(reached, []);
    assert!(told.contains("what you said to a: "), "{told}");
}

#[test]
fn in_any_order_each_recording_reaches_whom_it_was_for() {
    let mut seed = 7_u64;
    let mut draw = |end: usize| {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005);
        seed = seed.wrapping_add(1_442_695_040_888_963_407);
        usize::try_from(seed >> 33).unwrap_or(0) % end
    };
    for _ in 0..25 {
        let all: Vec<_> = (0..8)
            .map(|_| {
                let to = [None, Some("a"), Some("b")][draw(3)];
                let after = [0, 5, 60][draw(3)];
                let ends = [
                    Ends::Heard(after),
                    Ends::Heard(after),
                    Ends::Lost(after),
                    Ends::Empty,
                    Ends::Deaf,
                ][draw(5)];
                (to, ends)
            })
            .collect();
        let (mut reached, _) = speaks_to("pipeline-orders", &all);
        let mut expected = arrived(&all);
        reached.sort();
        expected.sort();
        assert_eq!(reached, expected, "{all:?}");
    }
}

/// A microphone that fails then must not end it before the words are there.
#[test]
fn back_at_33_slow_words_are_finished_though_the_next_recording_failed() {
    let mut talk = talk("pipeline-finish", "", json!({}), json!({}));
    let microphones = talk.microphones();
    if let Ok(mut all) = microphones.lock() {
        all.extend([Ends::Heard(150), Ends::Deaf]);
    }
    if let Ok(mut script) = talk.services.script.lock() {
        script.push_back((150, Some("slow words".to_owned())));
    }
    talk.pick(Some("a"));
    talk.app
        .world_mut()
        .resource_mut::<VoiceSettings>()
        .provider = None;
    talk.speak();
    talk.press();
    talk.until(|world| !world.resource::<Pipeline>().records_now());
    talk.pick(None);
    let words = talk.words(1);
    assert_eq!(words.iter().map(|(_, to)| to).collect::<Vec<_>>(), ["a"]);
    talk.until(|world| !world.resource::<Pipeline>().is_open());
}

/// 33 has a live call, so going by it closes the voice, but not before they are there.
#[test]
fn slow_words_are_finished_though_the_person_only_passes_by_33() {
    for next in ["a", "b"] {
        let mut talk = talk("pipeline-pass", "", json!({}), json!({}));
        let microphones = talk.microphones();
        if let Ok(mut all) = microphones.lock() {
            all.push_back(Ends::Heard(150));
        }
        if let Ok(mut script) = talk.services.script.lock() {
            script.push_back((150, Some("slow words".to_owned())));
        }
        talk.pick(Some("a"));
        talk.app
            .world_mut()
            .resource_mut::<VoiceSettings>()
            .provider = None;
        talk.speak();
        talk.pick(None);
        talk.pick(Some(next));
        let words = talk.words(1);
        assert_eq!(words.iter().map(|(_, to)| to).collect::<Vec<_>>(), ["a"]);
        talk.until(|world| !world.resource::<Pipeline>().is_open());
    }
}

/// The fox held still is the key, and is let go of after the person picked another agent.
#[test]
fn a_held_key_keeps_its_agent_and_closes_the_microphone_as_it_goes_up() {
    for next in [Some("b"), None] {
        let mut talk = talk("pipeline-held", "how is it", json!({}), json!({}));
        talk.app
            .add_message::<TalkKey>()
            .add_systems(Update, follow_key.after(crate::pipeline::turn));
        talk.pick(Some("a"));
        assert!(!talk.app.world().resource::<Pipeline>().records_now());
        let down = Instant::now();
        talk.app.world_mut().write_message(TalkKey::Down(down));
        talk.until(|world| world.resource::<Pipeline>().doing == Doing::Recording);
        talk.pick(next);
        assert_eq!(
            talk.app.world().resource::<Pipeline>().doing,
            Doing::Recording
        );
        let up = down + Duration::from_millis(500);
        talk.app.world_mut().write_message(TalkKey::Up(up));
        let words = talk.words(1);
        assert_eq!(words.iter().map(|(_, to)| to).collect::<Vec<_>>(), ["a"]);
        talk.until(|world| world.resource::<Pipeline>().doing == Doing::Nothing);
        assert!(!talk.app.world().resource::<Pipeline>().records_now());
        assert_eq!(talk.said(), "");
    }
}

/// The fox shows whom the recording says it is for, and not who is picked by
/// the time that the microphone is open.
#[test]
fn a_microphone_that_opens_late_is_open_to_whom_the_person_began_to_speak_to() {
    let mut talk = talk("pipeline-opens-late", "how is it", json!({}), json!({}));
    let devices = talk.app.world().resource::<Devices>().clone();
    let microphone = devices.microphone.clone();
    talk.app.insert_resource(Devices {
        microphone: Arc::new(move || {
            std::thread::sleep(Duration::from_millis(150));
            microphone()
        }),
        ..devices
    });
    for open in [false, true] {
        talk.app.world_mut().resource_mut::<VoiceWanted>().open = open;
        talk.app.update();
    }
    talk.pick(Some("a"));
    talk.press();
    talk.pick(Some("b"));
    talk.until(|world| world.resource::<Pipeline>().doing == Doing::Recording);
    let hears = talk.app.world().resource::<Pipeline>().hears.clone();
    let hears = hears.and_then(|hears| hears.partner().cloned());
    assert_eq!(hears, Some(partner("a")));
    talk.press();
    let words = talk.words(1);
    assert_eq!(words.iter().map(|(_, to)| to).collect::<Vec<_>>(), ["a"]);
    talk.until(|world| world.resource::<Pipeline>().hears.is_none());
}

/// What the live model had not passed on is lost then, which nobody can see.
#[test]
fn picking_another_agent_during_a_call_says_that_last_words_may_be_lost() {
    let mut talk = talk("pipeline-call", "how is it", json!({}), json!({}));
    talk.app
        .world_mut()
        .resource_mut::<VoiceSettings>()
        .provider = None;
    let (handle, ..) = Handle::channels();
    let mut live = talk.app.world_mut().resource_mut::<Live>();
    live.session = Some((Provider::OpenAi, Mutex::new(handle)));
    live.phase = Phase::Listening;
    talk.app.update();
    assert!(!talk.notices().contains("is over"));
    talk.pick(Some("a"));
    talk.app.update();
    assert!(talk.app.world().resource::<Live>().session.is_none());
    assert!(talk.notices().contains("the call is over"));
}

/// That a command goes back to 33, in the agents' pass as any does.
#[derive(Resource)]
struct GoesBack;

/// A command is run later in the frame than what the page does. The voice has to
/// turn all the same before it opens or closes anything.
#[test]
fn a_command_that_goes_back_to_33_opens_no_microphone_and_loses_no_words() {
    let local = json!({"base_url": LOCAL, "model": "m", "voice": "v"});
    let stt = json!({"base_url": LOCAL, "model": "m"});
    let mut talk = talk("pipeline-command", "", stt, local);
    let back = |mut companion: ResMut<Companion>, mut commands: Commands| {
        companion.pick(None);
        commands.remove_resource::<GoesBack>();
    };
    talk.app.add_message::<TalkKey>().add_systems(
        Update,
        (
            follow_key.after(crate::pipeline::turn).before(reconcile),
            back.in_set(AgentLoop).run_if(resource_exists::<GoesBack>),
        ),
    );
    // 33 has a live model, which could not be opened in secret: it has no key.
    let home = talk.app.world().resource::<RigHome>().0.clone();
    assert!(std::fs::remove_dir_all(home.root().join("auth")).is_ok());
    if let Ok(mut script) = talk.services.script.lock() {
        script.push_back((150, Some("slow words".to_owned())));
    }
    talk.pick(Some("a"));
    talk.app
        .world_mut()
        .resource_mut::<VoiceSettings>()
        .provider = None;
    let down = Instant::now();
    talk.app.world_mut().write_message(TalkKey::Down(down));
    talk.until(|world| world.resource::<Pipeline>().doing == Doing::Recording);
    let up = down + Duration::from_millis(500);
    talk.app.world_mut().write_message(TalkKey::Up(up));
    talk.until(|world| world.resource::<Pipeline>().doing == Doing::Transcribing);
    talk.app.insert_resource(GoesBack);
    talk.app.update();
    assert!(!talk.app.world().contains_resource::<GoesBack>());
    assert!(!talk.notices().contains("API key"), "{}", talk.notices());
    assert!(!talk.app.world().resource::<VoiceWanted>().open);
    let words = talk.words(1);
    assert_eq!(words.iter().map(|(_, to)| to).collect::<Vec<_>>(), ["a"]);
    talk.until(|world| !world.resource::<Pipeline>().is_open());
}

/// It is an answer to what was said before they turned away.
#[test]
fn an_answer_is_not_spoken_though_the_person_turned_back_before_the_words_were_there() {
    let mut talk = talk("pipeline-again", "", json!({}), json!({}));
    if let Ok(mut script) = talk.services.script.lock() {
        script.push_back((150, Some("slow words".to_owned())));
    }
    talk.pick(Some("a"));
    talk.speak();
    talk.pick(Some("b"));
    talk.pick(Some("a"));
    let words = talk.words(1);
    let (words, to) = words.first().expect("words");
    assert_eq!(to, "a");
    talk.answers(*words, Reply::Said("Old answer.".into()));
    for _ in 0..30 {
        talk.app.update();
        std::thread::sleep(Duration::from_millis(10));
    }
    assert_eq!(talk.spoken(), Vec::<String>::new());
}

/// The same with 33: its answer is there, and is not spoken.
#[test]
fn an_answer_of_33_to_what_was_said_before_they_turned_away_is_not_spoken() {
    let mut talk = talk("pipeline-33-again", "", json!({}), json!({}));
    if let Ok(mut script) = talk.services.script.lock() {
        script.push_back((150, Some("slow words".to_owned())));
    }
    talk.speak();
    talk.pick(Some("a"));
    talk.pick(None);
    let me = talk.me;
    talk.until(|world| tools::conversation(world, me).len() == 2);
    for _ in 0..30 {
        talk.app.update();
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(talk.said().starts_with("User: slow words\nAgent: "));
    assert_eq!(talk.spoken(), Vec::<String>::new());
}

/// 33 is at work, so what they said waits while they turn away and back.
#[test]
fn what_waits_for_33_as_they_turn_away_is_not_answered_aloud() {
    let mut talk = answering("pipeline-33-waits");
    let waits = Incoming::new("more words", DeliveryMode::Steer);
    let waits = (waits, ForAgent(talk.me), Spoken);
    let waits = talk.app.world_mut().spawn(waits).id();
    talk.app.update();
    assert!(talk.app.world().get::<Spoken>(waits).is_some());
    talk.pick(Some("a"));
    talk.pick(None);
    assert!(talk.app.world().get::<Incoming>(waits).is_some());
    assert!(talk.app.world().get::<Spoken>(waits).is_none());
}

#[test]
fn turning_voice_off_cancels_a_queued_recording() {
    let mut talk = talk("pipeline-queued", "hello", json!({}), json!({}));
    let (opened, attempts) = std::sync::mpsc::channel();
    let (release, blocked) = std::sync::mpsc::channel::<()>();
    let blocked = Mutex::new(blocked);
    let devices = talk.app.world().resource::<Devices>().clone();
    talk.app.insert_resource(Devices {
        microphone: Arc::new(move || {
            opened.send(()).expect("notify open");
            let _ = blocked.lock().expect("open gate").recv();
            Err("busy".into())
        }),
        ..devices
    });
    for open in [false, true] {
        talk.app.world_mut().resource_mut::<VoiceWanted>().open = open;
        talk.app.update();
    }
    talk.press();
    attempts
        .recv_timeout(std::time::Duration::from_secs(3))
        .expect("first open");
    talk.press();
    talk.press();
    talk.app.world_mut().resource_mut::<VoiceWanted>().open = false;
    talk.app.update();
    talk.app.world_mut().remove_resource::<Devices>();
    drop(release);
    assert!(matches!(
        attempts.recv_timeout(std::time::Duration::from_secs(3)),
        Err(std::sync::mpsc::RecvTimeoutError::Disconnected)
    ));
}
