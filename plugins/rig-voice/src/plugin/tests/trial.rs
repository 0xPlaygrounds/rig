//! Random schedules of a person at the fox, against a model of who must get
//! which words. The model is `reverify-e-47.md`, section 1, and its rules go by
//! their numbers there. The voice, what the fox does, the sending, both sessions
//! and the link between them are the product. The devices, the two speech
//! services, the models and 33's live model are scripted.
//!
//! `TRIAL_FROM`, `TRIAL_COUNT` and `TRIAL_THREADS` choose the seeds.

use std::collections::{BTreeMap, VecDeque};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Weak};

use super::*;
use crate::audio::{Device, Shared};
use crate::pipeline::{self, Devices};
use rig_computer_use::trial as fox;
use rig_harness::activity::ActivityPlugin;
use rig_harness::ask::Ask;
use rig_harness::companion::{Companion, Reply as Answer, Words};
use rig_harness::rig_core::completion::Message;
use rig_harness::rig_core::http_client::{
    Bytes, DynHttpClient, Error, HttpClientExt, Request, RequestBody, Response, ResponseBody,
};
use rig_harness::rig_core::test_utils::{MockRuntime, MockScript};
use rig_harness::rig_core::wasm_compat::WasmCompatSend;
use rig_harness_test_support::{Collected, collect, connect as model_of, first_agent};
use rig_node::{Client, NodePlugin, trial as sender};
use rig_nodes::{
    Grant, Grants, Link, Node as Endpoint, Op as Asks, Pending, Reject, Reply, Target,
};
use tokio::runtime::Handle as Runtime;

/// How long after a change of who is picked, or the end of a recording, what
/// was on its way may still show.
const GRACE: Duration = Duration::from_millis(400);
/// The same of what is spoken. A sentence that was given to the voice before the
/// change is asked for at once.
const CLOSE: Duration = Duration::from_millis(60);
/// How long a schedule has to come to rest.
const REST: Duration = Duration::from_secs(25);

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Who {
    Boss,
    A,
    B,
}

impl Who {
    fn name(self) -> &'static str {
        match self {
            Self::Boss => "33",
            Self::A => "Anna here",
            Self::B => "Bert there",
        }
    }

    /// What each of its answers begins with.
    fn mark(self) -> char {
        match self {
            Self::Boss => 'h',
            Self::A => 'a',
            Self::B => 'b',
        }
    }
}

/// What a recording comes to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Ends {
    Heard(u64),
    Lost(u64),
    Empty,
    Deaf,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Step {
    Pick(Who),
    /// `/talk-to-33`, which is run later in a frame than what the page does.
    Command,
    /// Somebody is picked on the page, and the command is run in the same frame.
    PickAndCommand(Who),
    /// The talk key goes down. The microphone is open after as many
    /// milliseconds.
    Down(Ends, u64),
    /// It goes up, after a hold or a tap.
    Up(bool),
    /// A tap on the fox, and the line she opens.
    Line,
    /// The line is sent, while her window has the keys still or not.
    Send(bool),
    Escape,
    /// The live model passes on what it heard.
    Live,
    /// The person is still talking to it as they pick another agent (?4).
    LiveCut(Who),
    /// Agent 33 asks the person something.
    Ask,
    LinkDown,
    LinkUp,
    /// The link goes with the next message, before it arrives or after.
    Cut(bool),
    /// B thinks for as long as this is on.
    Slow(bool),
    Remove,
    Pair,
    RestartLaptop,
    RestartServer,
    Wait(u16),
}

fn draw(seed: &mut u64, end: u64) -> u64 {
    *seed = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    let mixed = (*seed >> 29) ^ *seed;
    (mixed >> 16) % end
}

fn schedule(seed: u64) -> (bool, Vec<Step>) {
    let mut seed = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x5bd1_e995;
    for _ in 0..3 {
        draw(&mut seed, 2);
    }
    let live = draw(&mut seed, 2) == 0;
    let count = 10 + draw(&mut seed, 22);
    let mut steps = Vec::new();
    for _ in 0..count {
        let who = [Who::Boss, Who::A, Who::B, Who::B][draw(&mut seed, 4) as usize];
        let after = [0, 3, 40, 200][draw(&mut seed, 4) as usize];
        let ends = match draw(&mut seed, 10) {
            0 | 1 => Ends::Lost(after),
            2 => Ends::Empty,
            3 => Ends::Deaf,
            _ => Ends::Heard(after),
        };
        let even = draw(&mut seed, 2) == 0;
        let late = [0, 0, 15, 90][draw(&mut seed, 4) as usize];
        match draw(&mut seed, 100) {
            0..12 => steps.push(Step::Pick(who)),
            12..15 => steps.push(Step::Command),
            15..17 => steps.push(Step::PickAndCommand(who)),
            17..30 => steps.extend([Step::Down(ends, late), Step::Up(even)]),
            30..40 => steps.push(Step::Down(ends, late)),
            40..50 => steps.push(Step::Up(even)),
            50..58 => steps.extend([Step::Line, Step::Send(draw(&mut seed, 6) == 0)]),
            58..63 => steps.push(Step::Line),
            63..68 => steps.push(Step::Send(even)),
            68..70 => steps.push(Step::Escape),
            70..73 => steps.push(Step::Live),
            73 => steps.push(Step::LiveCut(who)),
            74..77 => steps.push(Step::Ask),
            77..79 => steps.push(Step::LinkDown),
            79..82 => steps.push(Step::LinkUp),
            82..85 => steps.push(Step::Cut(even)),
            85..88 => steps.push(Step::Slow(even)),
            88 => steps.push(Step::Remove),
            // With something that waits at B.
            89 => steps.extend([
                Step::Pick(Who::B),
                Step::Slow(true),
                Step::Line,
                Step::Send(false),
                Step::Line,
                Step::Send(false),
                Step::Wait(30),
                Step::Remove,
                Step::Slow(false),
            ]),
            90..92 => steps.push(Step::Pair),
            92..94 => steps.push(Step::RestartLaptop),
            94..96 => steps.push(Step::RestartServer),
            _ => steps.push(Step::Wait(draw(&mut seed, 120) as u16)),
        }
    }
    (live, steps)
}

/// The link between the machines, and what is to become of it.
#[derive(Default)]
struct Way {
    client: Option<Client>,
    /// What names the pairing now.
    pairing: Option<String>,
    link: Option<Link>,
    up: bool,
    cut: Option<bool>,
    /// What was said to be taken, by its words.
    accepted: Vec<String>,
}

/// Two machines of one thread of schedules. Their links are real ones.
struct Net {
    runtime: Runtime,
    laptop: Endpoint,
    server: Endpoint,
    grants: Grants,
    way: Arc<Mutex<Way>>,
}

fn locked<T>(it: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    it.lock().unwrap_or_else(|broken| broken.into_inner())
}

impl Net {
    fn new() -> Self {
        let runtime = rig_http::runtime::handle().expect("a runtime");
        let end = || runtime.block_on(Endpoint::loopback()).expect("an endpoint");
        let (laptop, server) = (end(), end());
        let (grants, way) = (Grants::default(), Arc::new(Mutex::new(Way::default())));
        let (serving, rights, on) = (server.clone(), grants.clone(), way.clone());
        runtime.spawn(async move {
            let handler = move |pending: Pending| {
                let way = on.clone();
                async move { answer(pending, &way).await }
            };
            serving.serve(rights, handler).await;
        });
        Self {
            runtime,
            laptop,
            server,
            grants,
            way,
        }
    }

    fn connect(&self) {
        let missing = {
            let way = locked(&self.way);
            way.up && way.link.is_none() && way.pairing.is_some()
        };
        if missing {
            let link = self.laptop.connect(self.server.address());
            let link = self.runtime.block_on(link).ok();
            locked(&self.way).link = link;
        }
    }

    fn cut(&self) {
        if let Some(link) = locked(&self.way).link.take() {
            link.close();
        }
    }
}

/// What the server's machine does with a request.
async fn answer(pending: Pending, way: &Mutex<Way>) -> Reply {
    let op = pending.request().op.clone();
    let (reads, text) = match op {
        Asks::Submit { text, .. } => (false, Some(text)),
        op => (op.reads(), None),
    };
    let (client, pairing) = {
        let mut way = locked(way);
        if text.is_some() && way.cut == Some(false) {
            way.cut = None;
            if let Some(link) = way.link.take() {
                link.close();
            }
            return Reply::Rejected(Reject::Busy);
        }
        (way.client.clone(), way.pairing.clone())
    };
    let (Some(client), Some(pairing)) = (client, pairing) else {
        return Reply::Rejected(Reject::Missing);
    };
    // The session knows the machine by its pairing, as `Pairing::admit` has it.
    let admit = move || pending.accept().map(|(_, request)| (pairing, request));
    let reply = client.ask(reads, Box::new(admit)).await;
    let mut way = locked(way);
    if let (Some(text), Reply::Accepted { .. }) = (text.clone(), &reply) {
        way.accepted.push(text);
    }
    if text.is_some() && way.cut == Some(true) {
        way.cut = None;
        if let Some(link) = way.link.take() {
            link.close();
        }
    }
    reply
}

/// Who is picked as sound is asked for, how often that changed, and when last.
type Now = Arc<Mutex<(Who, usize, Instant)>>;

/// The speech services and the devices of one run of the laptop's Rig.
#[derive(Clone)]
struct Sound {
    /// What each recording is transcribed to, and after how long. The level of its
    /// sound says which one it is.
    script: Arc<Mutex<BTreeMap<usize, (u64, Option<String>)>>>,
    /// How the microphone opens each time, and for which words. Each time that the
    /// voice is opened has its own, as a closed one still takes what it was told.
    microphone: Arc<Mutex<VecDeque<(Ends, u64, usize)>>>,
    /// The words of each time that it opened.
    opened: Arc<Mutex<Vec<usize>>>,
    open: Arc<Mutex<Vec<Weak<Mutex<Shared>>>>>,
    speakers: Arc<Mutex<Vec<Weak<Mutex<Shared>>>>>,
    now: Now,
    /// What was to be spoken, and who was picked then.
    spoken: Arc<Mutex<Vec<(String, Who, usize, Duration)>>>,
}

impl HttpClientExt for Sound {
    fn send(
        &self,
        request: Request<RequestBody>,
    ) -> impl Future<Output = Result<Response<ResponseBody>, Error>> + WasmCompatSend + 'static
    {
        let mut wait = 0;
        let hears = request.uri().path().ends_with("/audio/transcriptions");
        let body = match request.body() {
            RequestBody::Bytes(body) => body.clone(),
            RequestBody::Multipart(form) => form.encode().1,
        };
        let answer = if hears {
            let next = which(&body).and_then(|at| locked(&self.script).get(&at).cloned());
            let (after, text) = next.unwrap_or((0, Some("nobody said this".to_owned())));
            wait = after;
            let text = text.map(|text| Bytes::from(json!({"text": text}).to_string()));
            text.unwrap_or(Bytes::from_static(b"no transcript"))
        } else {
            let body: Value = serde_json::from_slice(&body).unwrap_or_default();
            let input = body.get("input").and_then(Value::as_str);
            let (who, epoch, since) = *locked(&self.now);
            let input = input.unwrap_or_default().to_owned();
            locked(&self.spoken).push((input, who, epoch, since.elapsed()));
            Bytes::from_static(&[0; 96])
        };
        async move {
            if wait > 0 {
                tokio::time::sleep(Duration::from_millis(wait)).await;
            }
            Ok(Response::new(ResponseBody::Complete(answer)))
        }
    }
}

/// The level of the sound of the recording `at`.
fn level(at: usize) -> i16 {
    i16::try_from(200 * (at + 1)).unwrap_or(i16::MAX)
}

/// Which recording is in `body`, by the middle of its sound.
fn which(body: &[u8]) -> Option<usize> {
    let riff = body.windows(4).position(|it| it == b"RIFF")?;
    let wav = body.get(riff..)?;
    let data = wav.windows(4).position(|it| it == b"data")?;
    let size = wav.get(data + 4..data + 8)?.try_into().ok()?;
    let size = usize::try_from(u32::from_le_bytes(size)).ok()?;
    let middle = data + 8 + size / 4 * 2;
    let sample = wav.get(middle..middle + 2)?.try_into().ok()?;
    let at = (i32::from(i16::from_le_bytes(sample)) + 100) / 200;
    usize::try_from(at - 1).ok()
}

impl Sound {
    /// What the speakers were given is played.
    fn play(&self) {
        locked(&self.speakers).retain(|it| {
            let speaker = it.upgrade();
            if let Some(speaker) = &speaker {
                locked(speaker).samples.clear();
            }
            speaker.is_some()
        });
    }

    fn devices(&self) -> Devices {
        let sound = self.clone();
        let speakers = self.speakers.clone();
        let speaker = move || {
            let shared = Arc::new(Mutex::new(Shared::default()));
            locked(&speakers).push(Arc::downgrade(&shared));
            Ok(Device::pretend(48_000, &shared))
        };
        Devices {
            microphone: Arc::new(move || {
                let next = locked(&sound.microphone).pop_front();
                let (ends, late, said) = next.unwrap_or((Ends::Empty, 0, usize::MAX));
                std::thread::sleep(Duration::from_millis(late));
                let samples = match ends {
                    Ends::Deaf => return Err("busy".to_owned()),
                    Ends::Empty => Vec::new(),
                    _ => vec![level(said); 4800],
                };
                locked(&sound.opened).push(said);
                let shared = Arc::new(Mutex::new(Shared::default()));
                locked(&shared).samples.extend(samples);
                locked(&sound.open).push(Arc::downgrade(&shared));
                Ok(Device::pretend(48_000, &shared))
            }),
            speaker: Arc::new(speaker),
        }
    }

    /// Whether a microphone is open.
    fn open(&self) -> bool {
        let mut open = locked(&self.open);
        open.retain(|it| it.strong_count() > 0);
        !open.is_empty()
    }
}

/// 33's live model, when its call is open.
#[derive(Resource)]
struct Call(Sender<Up>, Mutex<Receiver<Down>>);

/// Opens 33's live call in place of a provider, where `reconcile` would.
fn take_the_call(world: &mut World) {
    let wanted = world.resource::<VoiceWanted>().clone();
    let settings = world.resource::<VoiceSettings>().clone();
    let pipeline = world.resource::<Pipeline>();
    let piped = pipeline::chosen(&wanted, &settings, &pipeline.picked);
    if pipeline.is_wanted(&wanted) && !piped && world.resource::<Live>().session.is_none() {
        let selected = roster::selected(world);
        let (handle, ups, downs) = Handle::channels();
        world.insert_resource(Call(ups, Mutex::new(downs)));
        let mut live = world.resource_mut::<Live>();
        live.session = Some((Provider::OpenAi, Mutex::new(handle)));
        live.phase = Phase::Listening;
        live.announced = selected;
    }
}

/// Whether the model of an agent takes its time.
#[derive(Resource, Default)]
struct Slow(bool);

fn hold(
    slow: Res<Slow>,
    calls: Query<Entity, (ReadyToStart, With<TurnCall>)>,
    mut commands: Commands,
) {
    for call in calls.iter().filter(|_| slow.0) {
        commands.spawn(HoldOf(call));
    }
}

fn let_go(slow: Res<Slow>, held: Query<Entity, With<HoldOf>>, mut commands: Commands) {
    for hold in held.iter().filter(|_| !slow.0) {
        commands.entity(hold).despawn();
    }
}

/// Answers to tell apart, for the `run`th start of an agent.
fn answers(who: Who, run: usize) -> Model<MockScript, MockRuntime> {
    let all = (0..120).map(|at| reply(&format!("{}{run}x{at}.", who.mark())));
    Model::from_stream_turns(all)
}

/// The laptop's Rig: 33 and A, the voice and the fox.
struct Laptop {
    app: App,
    _wakes: Receiver<()>,
    boss: Entity,
    a: Entity,
    a_id: String,
    sound: Sound,
    home: Home,
}

/// The folder of this thread's laptop.
fn home_of(net: &Net) -> Home {
    let id = net.laptop.id();
    let name = format!("trial-{}", id.get(..12).unwrap_or_default());
    let path = std::env::current_exe().unwrap_or_default();
    Home::at(path.with_file_name(name))
}

fn laptop(net: &Net, store: &MemoryStore, run: usize, live: bool, now: &Now) -> Laptop {
    let fresh = run == 0;
    let (mut app, wakes) = app_on(store);
    let (boss, main) = (answers(Who::Boss, run), answers(Who::A, run));
    app.insert_resource(scripted_models([
        ("test/boss", &boss),
        ("test/model", &main),
    ]))
    .add_plugins((
        AgentPlugin,
        SessionLogPlugin,
        ActivityPlugin,
        CurrentAgentPlugin,
        CommandPlugin,
        AskPlugin,
        AttachPlugin,
        NodePlugin::new(net.laptop.id(), "laptop", [net.server.id()]),
    ))
    .register_type::<Unwritten>()
    .register_type::<VoiceWanted>();
    connect(&mut app);
    app.add_plugins(OrchestratorPlugin);
    if fresh {
        let model = |model: &str| ModelChoice(model.into());
        let tools = || ToolAccess::only(["read"]);
        let world = app.world_mut();
        spawn_root(world, (Name::new("main"), model("test/model"), tools()));
        spawn_root(world, (ORCHESTRATOR_ID.clone(), model("test/boss")));
    }
    let sound = Sound {
        script: Arc::default(),
        microphone: Arc::default(),
        opened: Arc::default(),
        open: Arc::default(),
        speakers: Arc::default(),
        now: now.clone(),
        spoken: Arc::default(),
    };
    let http = sound.clone();
    let mut models = app.world_mut().resource_mut::<Models>();
    models
        .0
        .wrap_http(move |_| DynHttpClient::new(http.clone()));
    let url = Some("http://localhost:9/v1".to_owned());
    let (stt, tts) = (SttSettings::default(), TtsSettings::default());
    app.insert_resource(sound.devices())
        .insert_resource(RigHome(home_of(net)))
        .insert_resource(VoiceSettings {
            provider: (!live).then(|| "pipeline".to_owned()),
            stt: SttSettings {
                base_url: url.clone(),
                model: Some("m".into()),
                ..stt
            },
            tts: TtsSettings {
                base_url: url,
                model: Some("m".into()),
                voice: Some("v".into()),
                ..tts
            },
            ..VoiceSettings::default()
        })
        .init_resource::<VoiceTuning>()
        .add_message::<TalkKey>()
        .add_systems(
            Update,
            (follow_key, take_the_call, reconcile)
                .chain()
                .after(pipeline::turn)
                .after(AgentLoop),
        );
    // It tells the fox whom the microphone is open to.
    app.init_resource::<AppStatus>()
        .add_systems(PostUpdate, show);
    collect::<Notice>(&mut app);
    fox::add(&mut app);
    app.finish();
    let way = net.way.clone();
    let link_to = move |node: &str| {
        let way = locked(&way);
        let there = way.up && way.pairing.as_deref() == Some(node);
        way.link.clone().filter(|_| there)
    };
    let (own, runtime) = (net.laptop.id(), net.runtime.clone());
    sender::add(&mut app, own, link_to, runtime, Duration::from_millis(700));
    app.update();
    let world = app.world_mut();
    let boss = orchestrator::find(world).expect("33");
    let mut agents = world.query_filtered::<(Entity, &AgentId), With<Agent>>();
    let mut agents = agents.iter(world);
    let (a, a_id) = agents.find(|(it, _)| *it != boss).expect("A");
    let a_id = a_id.0.clone();
    if fresh {
        begun(&mut app, boss);
        begun(&mut app, a);
        app.update();
        app.update();
    }
    Laptop {
        app,
        _wakes: wakes,
        boss,
        a,
        a_id,
        sound,
        home: home_of(net),
    }
}

/// Something in the conversation, so that the session is kept from the start.
fn begun(app: &mut App, agent: Entity) {
    if let Some(mut conversation) = app.world_mut().get_mut::<Conversation>(agent) {
        conversation.push(Message::user("before all"));
        conversation.push(Message::assistant("ready"));
    }
}

/// The server's Rig, with B.
struct Server {
    app: App,
    _wakes: Receiver<()>,
    b: Entity,
    b_id: String,
}

fn server(net: &Net, store: &MemoryStore, run: usize, known: Option<String>) -> Server {
    let (mut app, wakes) = app_on(store);
    app.add_plugins((
        AgentPlugin,
        SessionLogPlugin,
        ActivityPlugin,
        AskPlugin,
        NodePlugin::new(net.server.id(), "server", known),
    ))
    .init_resource::<Slow>()
    .add_systems(AgentPass, hold.in_set(Stage::Gate))
    .add_systems(Update, let_go.before(AgentLoop));
    // It has its model before its first turn, also after a restart.
    let model = answers(Who::B, run);
    let connects = move |new: Query<Entity, Added<Agent>>, mut commands: Commands| {
        for agent in &new {
            commands
                .entity(agent)
                .insert(model_of(&model).expect("a model"));
        }
    };
    app.add_systems(PreUpdate, connects);
    collect::<Notice>(&mut app);
    collect::<Recalled>(&mut app);
    app.finish();
    app.cleanup();
    app.update();
    let b = first_agent(app.world_mut()).expect("B");
    if run == 0 {
        begun(&mut app, b);
        app.update();
        app.update();
    }
    let b_id = app.world().get::<AgentId>(b).expect("an id").0.clone();
    let client = app.world().resource::<rig_node::Node>().client();
    net.grants.set(Grant {
        peer: net.laptop.id(),
        target: Target {
            node: net.server.id(),
            session: "server".to_owned(),
            agent: b_id.clone(),
        },
        write: true,
    });
    locked(&net.way).client = Some(client);
    Server {
        app,
        _wakes: wakes,
        b,
        b_id,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum How {
    Spoken,
    Typed,
    Live,
}

/// Something the person began to say, as the model has it.
#[derive(Clone, Debug)]
struct Said {
    word: String,
    to: Who,
    /// The pairing that was picked, for B.
    pairing: usize,
    how: How,
    /// How often who is picked had changed.
    epoch: usize,
    ends: Ends,
    /// It may be lost without a word (?1, ?2, ?3).
    excused: bool,
    /// Its pairing was over before B had it, so it must not come (M15).
    never: bool,
}

struct Trial<'a> {
    net: &'a Net,
    live: bool,
    stores: (MemoryStore, MemoryStore),
    laptop: Laptop,
    server: Server,
    runs: (usize, usize),
    now: Now,
    // The model.
    picked: Who,
    picked_pairing: usize,
    /// The pairing now, if there is one, and how many there were.
    paired: Option<usize>,
    pairings: usize,
    said: Vec<Said>,
    /// What is being said, by its place.
    recording: Option<usize>,
    /// The key that is down began it.
    began: bool,
    key: Option<Instant>,
    call: bool,
    line: Option<usize>,
    questions: usize,
    /// The person closed a line for 33 beside its question, which waits in Rig since.
    left: bool,
    /// For how many looks in a row she named another than the words are for.
    misnamed: usize,
    /// How often a name was looked at, in speech and in writing.
    looks: [usize; 2],
    quiet_since: Instant,
    // What was seen.
    told: Vec<String>,
    notices: Vec<String>,
    spoken: Vec<(String, Who, usize, Duration)>,
    wrong: Vec<String>,
    /// What is allowed or known, and is counted.
    counts: BTreeMap<&'static str, usize>,
}

impl<'a> Trial<'a> {
    fn new(net: &'a Net, live: bool) -> Self {
        let node = home_of(net).node();
        let _ = std::fs::create_dir_all(&node);
        let _ = std::fs::remove_file(node.join("not-sent.txt"));
        *locked(&net.way) = Way {
            pairing: Some("pair-0".to_owned()),
            up: true,
            ..Way::default()
        };
        let stores = (MemoryStore::default(), MemoryStore::default());
        let server = server(net, &stores.1, 0, Some("pair-0".to_owned()));
        net.connect();
        let now: Now = Arc::new(Mutex::new((Who::Boss, 0, Instant::now())));
        let laptop = laptop(net, &stores.0, 0, live, &now);
        Self {
            net,
            live,
            stores,
            laptop,
            server,
            runs: (0, 0),
            now,
            picked: Who::Boss,
            picked_pairing: 0,
            paired: Some(0),
            pairings: 1,
            said: Vec::new(),
            recording: None,
            began: false,
            key: None,
            call: false,
            line: None,
            questions: 0,
            left: false,
            misnamed: 0,
            looks: [0; 2],
            quiet_since: Instant::now(),
            told: Vec::new(),
            notices: Vec::new(),
            spoken: Vec::new(),
            wrong: Vec::new(),
            counts: BTreeMap::new(),
        }
    }

    fn count_one(&mut self, what: &'static str) {
        *self.counts.entry(what).or_default() += 1;
    }

    fn breaks(&mut self, rule: &str, what: String) {
        let wrong = format!("{rule}: {what}");
        if !self.wrong.contains(&wrong) {
            self.wrong.push(wrong);
        }
    }

    fn epoch(&self) -> usize {
        locked(&self.now).1
    }

    fn begin(&mut self, how: How, to: Who, ends: Ends) -> usize {
        let word = format!("word{}", self.said.len());
        let said = Said {
            word,
            to,
            pairing: self.picked_pairing,
            how,
            epoch: self.epoch(),
            ends,
            excused: false,
            never: false,
        };
        self.said.push(said);
        self.said.len() - 1
    }

    /// Both machines go on a little, and the person looks.
    fn frame(&mut self) {
        self.laptop.app.update();
        self.server.app.update();
        self.laptop.sound.play();
        self.look();
        std::thread::sleep(Duration::from_micros(300));
    }

    fn frames(&mut self, count: usize) {
        for _ in 0..count {
            self.frame();
        }
    }

    fn until(&mut self, limit: Duration, holds: impl Fn(&Self) -> bool) -> bool {
        let began = Instant::now();
        while !holds(self) {
            if began.elapsed() > limit {
                return false;
            }
            self.frame();
        }
        true
    }

    /// What the person can see or hear at any moment.
    fn look(&mut self) {
        let seen = fox::seen(self.laptop.app.world());
        if let Some(said) = &seen.said
            && self.told.last() != Some(said)
        {
            self.told.push(said.clone());
        }
        let said = seen.said.unwrap_or_default();
        // M9. What she is heard to say "To" is held against the recording that the
        // microphone is open for, whatever the person did since.
        let heard = locked(&self.laptop.sound.opened).last().copied();
        let about = match self.line {
            Some(line) if seen.line => Some(line),
            _ if seen.listens && !seen.line && !self.call => heard,
            _ => None,
        };
        let about = about.and_then(|at| self.said.get(at).cloned());
        let named = said.lines().next().and_then(|it| it.strip_prefix("To "));
        if let Some(about) = &about {
            self.looks[usize::from(about.how == How::Typed)] += 1;
        }
        let wanted = about.as_ref().filter(|it| it.to != Who::Boss);
        let wanted = wanted.map(|it| it.to.name());
        self.misnamed = match &about {
            Some(_) if named != wanted => self.misnamed + 1,
            _ => 0,
        };
        // What the voice tells her may be a look behind.
        if let (Some(about), 4) = (about, self.misnamed) {
            let what = format!("{about:?} is for {wanted:?}, she says {named:?}");
            self.breaks("M9", what);
        }
        // M17. A name that is shown at any other time is for what is begun now.
        if let (Some(named), false, false) = (named, seen.line, seen.listens) {
            let now = self.recording.and_then(|at| self.said.get(at));
            if now.is_some_and(|it| it.to.name() != named) {
                self.breaks(
                    "M17",
                    format!("she says {named} before the microphone is open"),
                );
            }
        }
        // M13. A question of 33 is not beside a line that goes to another.
        let other = |line: usize| self.said.get(line).is_some_and(|it| it.to != Who::Boss);
        if seen.line && self.line.is_some_and(other) && said.contains("Question ") {
            self.breaks(
                "M13",
                "33's question is beside another agent's line".to_owned(),
            );
        }
        // M11
        let quiet = self.quiet_since.elapsed() > GRACE;
        if self.recording.is_none() && quiet && self.laptop.sound.open() {
            self.breaks("M11", "the microphone is open and nobody talks".to_owned());
        }
        let live = self.laptop.app.world().resource::<Live>().session.is_some();
        if live && !self.call {
            self.breaks("M11", "33's live call is open and nobody called".to_owned());
        }
        // M13
        if self.questions > 0 && !self.left && self.picked != Who::Boss && quiet {
            let since = locked(&self.now).2.elapsed();
            if since > GRACE && !said.contains("33 has a question") {
                self.breaks("M13", "nothing says that 33 has a question".to_owned());
            }
        }
    }

    fn target(&self, who: Who) -> Target {
        let (node, session, agent) = match who {
            Who::Boss => (self.net.laptop.id(), "laptop", "orchestrator".to_owned()),
            Who::A => (self.net.laptop.id(), "laptop", self.laptop.a_id.clone()),
            Who::B => {
                let pairing = self.paired.unwrap_or(self.pairings - 1);
                (
                    format!("pair-{pairing}"),
                    "server",
                    self.server.b_id.clone(),
                )
            }
        };
        Target {
            node,
            session: session.to_owned(),
            agent,
        }
    }

    /// The person ends what they say.
    fn stop(&mut self) {
        self.recording = None;
        self.quiet_since = Instant::now();
    }

    fn key(&mut self, key: TalkKey) {
        self.laptop.app.world_mut().write_message(key);
        self.frame();
        // It may be read a frame later.
        self.frame();
    }

    fn down(&mut self, ends: Ends, late: u64) {
        if self.key.is_some() {
            return;
        }
        let at = Instant::now();
        self.key = Some(at);
        self.began = false;
        if self.live && self.picked == Who::Boss {
            self.call = !self.call;
            self.key(TalkKey::Down(at));
            // A call that ends may take a moment to be gone.
            self.until(GRACE, |it| {
                let live = it.laptop.app.world().resource::<Live>();
                live.session.is_some() == it.call
            });
            return;
        }
        if let Some(ends) = self.recording {
            self.stop();
            self.key(TalkKey::Down(at));
            return self.see_the_question(self.is_for_another(ends));
        }
        let said = self.begin(How::Spoken, self.picked, ends);
        self.devices_of_their_own();
        locked(&self.laptop.sound.microphone).push_back((ends, late, said));
        let word = self.said.last().map(|it| it.word.clone());
        let heard = match ends {
            Ends::Heard(after) => Some((after, word)),
            Ends::Lost(after) => Some((after, None)),
            Ends::Empty | Ends::Deaf => None,
        };
        locked(&self.laptop.sound.script).extend(heard.map(|heard| (said, heard)));
        self.recording = Some(said);
        self.began = true;
        let before = self.count("cannot record");
        self.key(TalkKey::Down(at));
        let limit = Duration::from_secs(5);
        if ends == Ends::Deaf {
            // The person sees that, and does not go on talking.
            if !self.until(limit, |it| it.count("cannot record") > before) {
                self.breaks(
                    "M8",
                    "nothing says that the microphone does not open".to_owned(),
                );
            }
            self.stop();
            self.began = false;
        }
    }

    /// Once the voice is closed, the next one has devices that the one before does
    /// not take from.
    fn devices_of_their_own(&mut self) {
        let world = self.laptop.app.world_mut();
        if !world.resource::<Pipeline>().is_open() {
            self.laptop.sound.microphone = Arc::default();
            world.insert_resource(self.laptop.sound.devices());
        }
    }

    fn up(&mut self, held: bool) {
        let Some(down) = self.key.take() else { return };
        let ends = self.recording.filter(|_| held && self.began);
        if ends.is_some() {
            self.stop();
        }
        let for_as_long = Duration::from_millis(if held { 1_000 } else { 60 });
        self.key(TalkKey::Up(down + for_as_long));
        self.see_the_question(ends.is_some_and(|at| self.is_for_another(at)));
    }

    /// How many notices so far have `text` in them.
    fn count(&self, text: &str) -> usize {
        let now = &self.laptop.app.world().resource::<Collected<Notice>>().0;
        let now = now.iter().filter(|it| it.text.contains(text)).count();
        now + self.notices.iter().filter(|it| it.contains(text)).count()
    }

    /// Who is picked is `who` from here on. Whether that is another than before.
    fn turns(&mut self, who: Who) -> bool {
        let pairing = self.paired.unwrap_or(self.pairings - 1);
        let same = self.picked == who && (who != Who::B || pairing == self.picked_pairing);
        if !same {
            self.picked = who;
            self.picked_pairing = pairing;
            let mut now = locked(&self.now);
            *now = (who, now.1 + 1, Instant::now());
            drop(now);
            // 33's live call is over, and does not come back by itself. What is
            // being said then ends, and goes where it was going.
            self.call = false;
            if self.live && who == Who::Boss && self.recording.is_some() {
                self.stop();
            }
        }
        !same
    }

    fn pick(&mut self, who: Who) {
        let target = self.target(who);
        let turned = self.turns(who);
        sender::pick(&mut self.laptop.app, target, who.name());
        self.frames(2);
        self.see_who_is_picked("picking");
        self.see_the_question(turned);
    }

    /// The person goes back to 33 by the command. `first` was picked on the page just
    /// before it, in the same frame.
    fn command(&mut self, first: Option<Who>) {
        let mut turned = false;
        if let Some(who) = first {
            let target = self.target(who);
            turned = self.turns(who);
            sender::pick(&mut self.laptop.app, target, who.name());
        }
        turned |= self.turns(Who::Boss);
        // As it is typed: it is run in the agents' pass.
        let back = Incoming::new("/talk-to-33", DeliveryMode::Steer);
        let to = ForAgent(self.laptop.boss);
        self.laptop.app.world_mut().spawn((back, to));
        self.frames(2);
        self.see_who_is_picked("the command");
        self.see_the_question(turned);
    }

    fn is_for_another(&self, at: usize) -> bool {
        self.said.get(at).is_some_and(|it| it.to != Who::Boss)
    }

    fn see_the_question(&mut self, turned: bool) {
        if turned && self.picked == Who::Boss && self.left {
            self.count_one(
                "back at 33, whose question was left before (rule changed after results)",
            );
        }
        // Not beside what goes to another: it is there once that is over.
        let other = |at: usize| self.said.get(at).is_some_and(|it| it.to != Who::Boss);
        let beside = self.line.is_some_and(other) || self.recording.is_some_and(other);
        if turned && self.picked == Who::Boss && self.questions > 0 && !self.left && !beside {
            let asks = |it: &Self| {
                let seen = fox::seen(it.laptop.app.world());
                seen.said.is_some_and(|it| it.contains("Question "))
            };
            if !self.until(GRACE, asks) {
                self.breaks("M13", "33's question is not shown on going back".to_owned());
            }
        }
    }

    fn see_who_is_picked(&mut self, after: &str) {
        let companion = self.laptop.app.world().resource::<Companion>();
        let now = companion.partner().map(|it| it.name.clone());
        let wanted = (self.picked != Who::Boss).then(|| self.picked.name().to_owned());
        if now != wanted {
            self.breaks(
                "M14",
                format!("{wanted:?} was picked, and after {after} {now:?} is"),
            );
        }
    }

    fn open_line(&mut self) {
        if self.line.is_some() {
            return;
        }
        fox::tap(self.laptop.app.world_mut());
        let opened = |it: &Self| fox::seen(it.laptop.app.world()).line;
        // The last line is sent first, for which its window may have a second.
        let (picked, limit) = (self.picked, Duration::from_secs(5));
        let began = Instant::now();
        while !opened(self) && began.elapsed() < limit {
            self.laptop.app.update();
            self.server.app.update();
            std::thread::sleep(Duration::from_micros(300));
        }
        if opened(self) {
            self.line = Some(self.begin(How::Typed, picked, Ends::Heard(0)));
            self.look();
        } else {
            self.breaks("M3", "the line does not open".to_owned());
        }
    }

    fn end_line(&mut self, sends: bool, focused: bool) {
        let Some(line) = self.line.take() else { return };
        let for_33 = self.said.get(line).is_some_and(|it| it.to == Who::Boss);
        self.left |= for_33 && self.questions > 0;
        let word = self.said.get(line).map(|it| it.word.clone());
        if !sends && let Some(said) = self.said.get_mut(line) {
            said.excused = true; // ?3
        }
        let world = self.laptop.app.world_mut();
        fox::focus(world, focused);
        fox::wrote(world, word.filter(|_| sends));
        self.frames(2);
        self.see_the_question(!for_33);
        if focused {
            self.frames(4);
            // The keys are back where they were, or not for a second.
            if line % 3 != 0 {
                fox::focus(self.laptop.app.world_mut(), false);
            }
        }
    }

    fn take(&mut self, step: Step) {
        self.net.connect();
        match step {
            Step::Pick(who) => self.pick(who),
            Step::Command => self.command(None),
            Step::PickAndCommand(who) => self.command(Some(who)),
            Step::Down(ends, late) => self.down(ends, late),
            Step::Up(held) => self.up(held),
            Step::Line => self.open_line(),
            Step::Send(focused) => self.end_line(true, focused),
            Step::Escape => self.end_line(false, false),
            Step::Live => {
                if self.call {
                    let said = self.begin(How::Live, Who::Boss, Ends::Heard(0));
                    let word = self.said.get(said).map(|it| it.word.clone());
                    let call = self.laptop.app.world().resource::<Call>();
                    let _ = call.0.send(Up::Heard(word.unwrap_or_default()));
                    self.frames(2); // ?4
                }
            }
            Step::LiveCut(who) => {
                if self.call && who != Who::Boss {
                    let before = self.count("call with 33 is over");
                    let said = self.begin(How::Live, Who::Boss, Ends::Heard(0));
                    if let Some(said) = self.said.get_mut(said) {
                        said.excused = true;
                    }
                    self.pick(who);
                    self.frames(3);
                    let told = self.count("call with 33 is over") > before;
                    self.count_one(if told { "?4 told" } else { "?4 NOT TOLD" });
                }
            }
            Step::Ask => {
                self.questions += 1;
                let ask = Ask::yes_no(format!("Question {}", self.questions));
                let boss = self.laptop.boss;
                self.laptop.app.world_mut().spawn((ask, ForAgent(boss)));
                self.quiet_since = self.quiet_since.max(Instant::now());
            }
            Step::LinkDown => {
                locked(&self.net.way).up = false;
                self.net.cut();
            }
            Step::LinkUp => {
                locked(&self.net.way).up = true;
                self.net.connect();
            }
            Step::Cut(after) => locked(&self.net.way).cut = Some(after),
            Step::Slow(slow) => self.server.app.world_mut().resource_mut::<Slow>().0 = slow,
            Step::Remove => self.remove(),
            Step::Pair => {
                if self.paired.is_none() {
                    let pairing = self.pairings;
                    self.pairings += 1;
                    self.paired = Some(pairing);
                    locked(&self.net.way).pairing = Some(format!("pair-{pairing}"));
                    self.grant();
                    self.net.connect();
                }
            }
            Step::RestartLaptop => self.restart_laptop(),
            Step::RestartServer => self.restart_server(),
            Step::Wait(ms) => {
                let until = Instant::now() + Duration::from_millis(ms.into());
                while Instant::now() < until {
                    self.frame();
                }
            }
        }
        self.frame();
    }

    fn grant(&self) {
        self.net.grants.set(Grant {
            peer: self.net.laptop.id(),
            target: Target {
                node: self.net.server.id(),
                session: "server".to_owned(),
                agent: self.server.b_id.clone(),
            },
            write: true,
        });
    }

    /// As `rig node unpair` at the server, or at the laptop.
    fn remove(&mut self) {
        let Some(pairing) = self.paired.take() else {
            return;
        };
        let target = Target {
            node: self.net.server.id(),
            session: "server".to_owned(),
            agent: self.server.b_id.clone(),
        };
        self.net.grants.remove(&self.net.laptop.id(), &target);
        locked(&self.net.way).pairing = None;
        self.net.cut();
        let client = locked(&self.net.way).client.clone();
        let gone = client.map(|client| client.remove(format!("pair-{pairing}")));
        self.frames(3);
        drop(gone);
        // What waited there is dropped (?2). What an agent has begun with stays.
        let there = self.heard_by(Who::B);
        for said in self.said.iter_mut().filter(|it| it.to == Who::B) {
            said.never |= said.pairing == pairing && !there.contains_key(&said.word);
            said.excused |= !there.contains_key(&said.word)
                && said.pairing == pairing
                && locked(&self.net.way).accepted.contains(&said.word);
        }
    }

    /// The words of the person that `who` has in its conversation, each as often
    /// as it is there.
    fn heard_by(&self, who: Who) -> BTreeMap<String, usize> {
        let (app, agent) = match who {
            Who::Boss => (&self.laptop.app, self.laptop.boss),
            Who::A => (&self.laptop.app, self.laptop.a),
            Who::B => (&self.server.app, self.server.b),
        };
        let mut heard = BTreeMap::new();
        for (by, text) in tools::conversation(app.world(), agent) {
            if by == "User" {
                for line in text.lines() {
                    *heard.entry(line.to_owned()).or_default() += 1;
                }
            }
        }
        heard
    }

    /// The words that B took in and has not begun with.
    fn waits_at_b(&mut self) -> Vec<String> {
        let world = self.server.app.world_mut();
        let mut all = world.query_filtered::<&Incoming, (Without<Outcome>, Without<Settled>)>();
        all.iter(world).map(Incoming::joined_text).collect()
    }

    /// What the laptop's Rig said so far is kept, as it ends.
    fn keep(&mut self) {
        let notices = &self.laptop.app.world().resource::<Collected<Notice>>().0;
        let notices = notices.iter().map(|it| it.text.clone());
        self.notices.extend(notices.collect::<Vec<_>>());
        let spoken = std::mem::take(&mut *locked(&self.laptop.sound.spoken));
        self.spoken.extend(spoken);
    }

    fn restart_laptop(&mut self) {
        // ?1: what is on its way to be accepted can be lost.
        let all = [Who::Boss, Who::A, Who::B].map(|who| self.heard_by(who));
        let accepted = locked(&self.net.way).accepted.clone();
        for said in &mut self.said {
            let there = all.iter().any(|it| it.contains_key(&said.word));
            said.excused |= !there && !accepted.contains(&said.word);
        }
        self.keep();
        self.runs.0 += 1;
        let (store, run) = (self.stores.0.clone(), self.runs.0);
        // The old one is gone before the new one starts.
        let next = {
            let old = std::mem::replace(&mut self.laptop.app, App::new());
            drop(old);
            laptop(self.net, &store, run, self.live, &self.now)
        };
        self.laptop = next;
        (self.recording, self.line, self.key) = (None, None, None);
        self.began = false;
        (self.questions, self.left) = (0, false);
        self.quiet_since = Instant::now();
        // Whether 33's own call is back is as it was before (M12).
        self.frames(2);
        self.call &= self.laptop.app.world().resource::<Live>().session.is_some();
        self.see_who_is_picked("a restart");
    }

    fn restart_server(&mut self) {
        locked(&self.net.way).client = None;
        self.net.cut();
        self.runs.1 += 1;
        let (store, run) = (self.stores.1.clone(), self.runs.1);
        let old = std::mem::replace(&mut self.server.app, App::new());
        drop(old);
        let known = locked(&self.net.way).pairing.clone();
        self.server = server(self.net, &store, run, known);
        if self.paired.is_none() {
            let target = Target {
                node: self.net.server.id(),
                session: "server".to_owned(),
                agent: self.server.b_id.clone(),
            };
            self.net.grants.remove(&self.net.laptop.id(), &target);
        }
        self.net.connect();
    }

    fn rests(&self) -> bool {
        let world = self.laptop.app.world();
        let voice = world.resource::<Pipeline>();
        let busy = |app: &App, agent| app.world().get::<ActiveTurn>(agent).is_some();
        let seen = fox::seen(world);
        voice.ended()
            && voice.doing == Doing::Nothing
            && !seen.sending
            && !busy(&self.laptop.app, self.laptop.boss)
            && !busy(&self.laptop.app, self.laptop.a)
            && !busy(&self.server.app, self.server.b)
    }

    /// What is not at rest.
    fn restless(&mut self) -> String {
        let waits = self.words_wait();
        let world = self.laptop.app.world();
        let voice = world.resource::<Pipeline>();
        let busy = |app: &App, agent| app.world().get::<ActiveTurn>(agent).is_some();
        format!(
            "recordings ended {}, voice {:?}, sending {}, words wait {waits}, turns {:?}",
            voice.ended(),
            voice.doing,
            fox::seen(world).sending,
            [
                busy(&self.laptop.app, self.laptop.boss),
                busy(&self.laptop.app, self.laptop.a),
                busy(&self.server.app, self.server.b),
            ]
        )
    }

    fn words_wait(&mut self) -> bool {
        let world = self.laptop.app.world_mut();
        let mut words = world.query_filtered::<&Answer, With<Words>>();
        words.iter(world).any(|it| !it.is_over())
    }

    /// Everything comes to its end, and is held against the model.
    fn end(mut self) -> Played {
        self.end_line(false, false);
        if self.recording.is_some() {
            self.up(true);
        }
        if self.recording.is_some() {
            self.down(Ends::Empty, 0);
            self.up(false);
        }
        self.up(false);
        fox::focus(self.laptop.app.world_mut(), false);
        self.server.app.world_mut().resource_mut::<Slow>().0 = false;
        let (began, mut still) = (Instant::now(), 0);
        while still < 12 {
            if began.elapsed() > REST {
                let why = self.restless();
                self.breaks("unfinished", why);
                break;
            }
            self.frame();
            let waits = self.words_wait();
            still = if self.rests() && !waits { still + 1 } else { 0 };
        }
        // M13, and then the person answers all, so that nothing hides what she says.
        let world = self.laptop.app.world_mut();
        let mut asks = world.query_filtered::<(Entity, &Decision), With<Ask>>();
        let asks = asks.iter(world).filter(|(_, it)| !it.is_decided());
        let asks: Vec<_> = asks.map(|(ask, _)| ask).collect();
        if asks.len() != self.questions {
            let what = format!(
                "{} of 33's {} questions are open",
                asks.len(),
                self.questions
            );
            self.breaks("M13", what);
        }
        for ask in asks {
            self.laptop.app.world_mut().despawn(ask);
        }
        self.questions = 0;
        self.frames(4);
        self.keep();
        let [speech, line] = self.looks;
        *self.counts.entry("looks at a name in speech").or_default() += speech;
        *self.counts.entry("looks at a name in a line").or_default() += line;
        self.judge();
        if !self.wrong.is_empty() {
            let waits = self.waits_at_b();
            let world = self.server.app.world();
            let notices = &world.resource::<Collected<Notice>>().0;
            let notices: Vec<_> = notices.iter().map(|it| it.text.clone()).collect();
            let back = &world.resource::<Collected<Recalled>>().0;
            let back: Vec<_> = back.iter().map(|it| it.text.clone()).collect();
            let all = tools::conversation(world, self.server.b);
            let seen = format!(
                "SEEN: she said {:?}, notices {:?}, accepted {:?}. B has {all:?}, waiting \
                 {waits:?}, notices {notices:?}, given back {back:?}",
                self.told,
                self.notices,
                locked(&self.net.way).accepted,
            );
            self.wrong.push(seen);
        }
        (self.wrong, self.counts)
    }

    fn judge(&mut self) {
        let agents = [Who::Boss, Who::A, Who::B];
        let heard = agents.map(|who| (who, self.heard_by(who)));
        let waiting = self.waits_at_b();
        let (mut lost, mut empty, mut deaf) = (0, 0, 0);
        let file = self.laptop.home.node().join("not-sent.txt");
        let kept = std::fs::read_to_string(file).unwrap_or_default();
        // The frozen version is known not to keep them.
        let keeps = env("TRIAL_KEEPS", 0) == 1;
        // The voice tells of each failure in the terminal, without the words. The fox
        // tells the words, and only the last of several at once.
        let mut nameless = agents.map(|who| {
            let of = self.count(&format!("Voice: {}: ", who.name()));
            let shown = self
                .said
                .iter()
                .filter(|it| it.to == who && it.how == How::Spoken);
            let shown = shown.filter(|it| {
                let line = format!("> {}", it.word);
                self.told
                    .iter()
                    .any(|said| said.lines().any(|it| it == line))
            });
            (who, of.saturating_sub(shown.count()))
        });
        for said in self.said.clone() {
            let Said { word, to, .. } = &said;
            match said.ends {
                Ends::Lost(_) => lost += usize::from(!said.excused),
                Ends::Empty => empty += usize::from(!said.excused),
                Ends::Deaf => deaf += usize::from(!said.excused),
                Ends::Heard(_) => {}
            }
            let of = |who: Who| {
                let (_, heard) = heard.iter().find(|(it, _)| *it == who)?;
                heard.get(word).copied()
            };
            for who in agents {
                let times = of(who).unwrap_or_default();
                if who != *to && times > 0 {
                    let what = format!("{said:?} is with {}", who.name());
                    self.breaks("M4 WRONG AGENT", what);
                } else if times > 1 {
                    self.breaks("M4 TWICE", format!("{said:?} is there {times} times"));
                }
            }
            let there = of(*to).unwrap_or_default() > 0;
            if said.never && there {
                self.breaks("M15", format!("{said:?} came after its pairing was over"));
            }
            if said.never && !there {
                let waited = locked(&self.net.way).accepted.contains(word);
                self.count_one(match waited {
                    true => "waited at B as its pairing ended, and dropped",
                    false => "over before B had it",
                });
            }
            let heard_words = matches!(said.ends, Ends::Heard(_));
            if said.excused && !there && heard_words && said.how != How::Live {
                self.count_one("lost as allowed (?1, ?2, ?3)");
            }
            let about: Vec<_> = (self.told.iter())
                .filter(|it| it.lines().any(|line| line == format!("> {word}")))
                .cloned()
                .collect();
            let says = |text: &str| about.iter().any(|it| it.contains(text));
            if *to == Who::B && there && says("not found here") {
                self.count_one("its answer was not found");
            }
            // M7
            if there && says("not sent") {
                self.breaks("M7", format!("{said:?} is there, she said {about:?}"));
            }
            // M18
            if says("not sent") {
                let kept = kept.lines().any(|line| line == word);
                let shown = self.told.last();
                let shown = shown.is_some_and(|it| it.contains(&format!("> {word}")));
                match (kept || shown, keeps) {
                    (true, _) => self.count_one("not sent, and kept"),
                    (false, true) => self.breaks("M18", format!("{said:?} is not kept")),
                    (false, false) => self.count_one("M18 not kept"),
                }
            }
            // M6
            let has_words = matches!(said.ends, Ends::Heard(_));
            let left = nameless.iter_mut().find(|(who, _)| who == to);
            let left = left.filter(|(_, left)| *left > 0 && said.how == How::Spoken);
            let untold = has_words && !there && !said.excused && about.is_empty();
            let in_file = keeps && kept.lines().any(|line| line == word);
            let shown = self.told.iter().any(|it| it.contains("not sent"));
            if untold && in_file && shown {
                self.count_one("not shown, as another failed at once, and kept");
                continue;
            }
            if let (true, Some((_, left))) = (untold, left) {
                *left -= 1;
                self.count_one("told in the terminal, without the words");
            } else if untold {
                self.breaks(
                    "M6 LOST",
                    format!("{said:?} is nowhere, and nothing was said"),
                );
            }
            // What B was said to have taken is there.
            let accepted = locked(&self.net.way).accepted.contains(word);
            let waits = waiting.iter().any(|it| it == word);
            if *to == Who::B && accepted && !there && waits {
                self.count_one("accepted, and waits after a restart");
            } else if *to == Who::B && accepted && !there && !said.excused {
                self.breaks("M6 LOST", format!("{said:?} was accepted and is not there"));
            }
        }
        // M8
        for (times, text) in [
            (lost, "speech to text"),
            (empty, "heard nothing"),
            (deaf, "cannot record"),
        ] {
            let told = self.count(text);
            if told < times {
                self.breaks("M8", format!("{text:?} was said {told} times, not {times}"));
            }
        }
        let waiting = locked(&self.laptop.sound.microphone).len();
        if waiting > 0 {
            self.breaks("M11", format!("{waiting} recordings never began"));
        }
        self.judge_spoken();
    }

    /// M10
    fn judge_spoken(&mut self) {
        let mut before = BTreeMap::<String, usize>::new();
        for (text, now, epoch, since) in self.spoken.clone() {
            let text = text.trim().to_owned();
            let times = before.entry(text.clone()).or_default();
            *times += 1;
            if *times > 1 {
                self.breaks("M10 TWICE", format!("{text} was spoken {times} times"));
            }
            let who = [Who::Boss, Who::A, Who::B];
            let who = who.into_iter().find(|it| text.starts_with(it.mark()));
            let Some(who) = who else { continue };
            if who != now && since > CLOSE {
                let what = format!(
                    "{text} was spoken {since:?} after {} was picked",
                    now.name()
                );
                self.breaks("M10 WRONG AGENT", what);
            }
            if who != now {
                continue;
            }
            // Something that was spoken to it since it was picked is before it.
            let (app, agent) = match who {
                Who::Boss => (&self.laptop.app, self.laptop.boss),
                Who::A => (&self.laptop.app, self.laptop.a),
                Who::B => (&self.server.app, self.server.b),
            };
            let all = tools::conversation(app.world(), agent);
            let end = all.iter().position(|(_, it)| it.contains(text.as_str()));
            let words: Vec<_> = (all.iter().take(end.unwrap_or(0)))
                .flat_map(|(_, it)| it.lines())
                .collect();
            let asked = self.said.iter().any(|said| {
                let spoken = said.how == How::Spoken && said.to == who;
                spoken && said.epoch == epoch && words.contains(&said.word.as_str())
            });
            if !asked && since > CLOSE && end.is_some() {
                let what = format!("{text} was spoken, and is no answer to what was said");
                self.breaks("M10", what);
            }
        }
    }
}

/// What broke, if anything did, and what was counted.
type Played = (Vec<String>, BTreeMap<&'static str, usize>);

/// Plays `steps`.
fn play(net: &Net, live: bool, steps: &[Step]) -> Played {
    let played = catch_unwind(AssertUnwindSafe(|| {
        let mut trial = Trial::new(net, live);
        for step in steps {
            trial.take(*step);
        }
        trial.end()
    }));
    played.unwrap_or_else(|why| {
        let text = why.downcast_ref::<String>().cloned();
        let text = text.or_else(|| Some((*why.downcast_ref::<&str>()?).to_owned()));
        let wrong = vec![format!("panic: {}", text.unwrap_or_default())];
        (wrong, BTreeMap::new())
    })
}

/// The rule that a line of [`play`] names.
fn rule(wrong: &str) -> &str {
    wrong.split(':').next().unwrap_or_default()
}

/// Leaves out steps as long as `wanted` still breaks.
fn shrink(net: &Net, live: bool, steps: &[Step], wanted: &str) -> Vec<Step> {
    let fails = |steps: &[Step]| {
        let (wrong, _) = play(net, live, steps);
        wrong.iter().any(|it| rule(it) == wanted)
    };
    let (mut steps, mut size) = (steps.to_vec(), steps.len() / 2);
    let began = Instant::now();
    while size > 0 && began.elapsed() < Duration::from_secs(env("TRIAL_SHRINK", 300)) {
        let mut at = 0;
        while at < steps.len() {
            let end = (at + size).min(steps.len());
            let mut fewer = steps.clone();
            fewer.drain(at..end);
            match fails(&fewer) {
                true => steps = fewer,
                false => at = end,
            }
        }
        size /= 2;
    }
    steps
}

fn env(name: &str, default: u64) -> u64 {
    let given = std::env::var(name).ok();
    given.and_then(|it| it.parse().ok()).unwrap_or(default)
}

/// Each block of seeds is fixed before it runs. Every failure is played three
/// times more and then shrunk.
#[test]
#[ignore = "it takes long: TRIAL_FROM, TRIAL_COUNT, TRIAL_THREADS"]
fn whoever_is_picked_gets_the_words_in_random_schedules() {
    let (from, count) = (env("TRIAL_FROM", 1), env("TRIAL_COUNT", 50));
    let next = Arc::new(AtomicU64::new(from));
    let (failed, said) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
    let threads = env("TRIAL_THREADS", 8);
    let began = Instant::now();
    let all = Mutex::new(BTreeMap::<&str, usize>::new());
    let counts = &all;
    let small = Mutex::new(BTreeMap::<String, usize>::new());
    let shrunk = &small;
    std::thread::scope(|scope| {
        for _ in 0..threads {
            let (next, failed, said) = (next.clone(), failed.clone(), said.clone());
            scope.spawn(move || {
                let net = Net::new();
                loop {
                    let seed = next.fetch_add(1, Ordering::SeqCst);
                    if seed >= from + count {
                        return;
                    }
                    let (live, steps) = schedule(seed);
                    let talks =
                        |it: &&Step| matches!(it, Step::Down(..) | Step::Send(_) | Step::Live);
                    said.fetch_add(steps.iter().filter(talks).count(), Ordering::SeqCst);
                    let (wrong, counted) = play(&net, live, &steps);
                    for (what, times) in counted {
                        *locked(counts).entry(what).or_insert(0) += times;
                    }
                    let Some(first) = wrong.first().map(|it| rule(it).to_owned()) else {
                        continue;
                    };
                    failed.fetch_add(1, Ordering::SeqCst);
                    let again = (0..3).filter(|_| {
                        let (again, _) = play(&net, live, &steps);
                        again.iter().any(|it| rule(it) == first)
                    });
                    let again = again.count();
                    println!("FAILED seed {seed} live {live}, again {again} of 3: {wrong:#?}");
                    let shrink_it = again == 3 && {
                        let mut shrunk = locked(shrunk);
                        let times = shrunk.entry(first.clone()).or_insert(0);
                        *times += 1;
                        *times < 4
                    };
                    if shrink_it {
                        let small = shrink(&net, live, &steps, &first);
                        let (wrong, _) = play(&net, live, &small);
                        println!("SMALLEST of seed {seed} live {live}: {small:?}\n{wrong:#?}");
                    } else {
                        println!("STEPS of seed {seed}: {steps:?}");
                    }
                }
            });
        }
    });
    let failed = failed.load(Ordering::SeqCst);
    println!(
        "TRIAL: seeds {from} to {}, {} steps that talk, {failed} failed, {:?}",
        from + count - 1,
        said.load(Ordering::SeqCst),
        began.elapsed()
    );
    println!("COUNTS: {:?}", locked(&all));
    assert_eq!(failed, 0);
}
