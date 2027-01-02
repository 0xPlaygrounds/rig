//! The fox as a program of its own: whom she is for is the node's to say, and what is
//! written to her goes there with the commands that a page uses. It has no agents and no
//! session, and never speaks with another machine itself.
//!
//! What she hears comes in where a written line does: words, with whom they were begun
//! for. What hears and speaks is a [`Voice`] that she is given. The microphone is open
//! only from a press of the talk key on, for whom is picked then, and only while she is
//! there to show it.

mod ended;

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{BufRead, BufReader, Write};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
use std::thread::{self, sleep};
use std::time::{Duration, Instant};

use bevy::render::pipelined_rendering::PipelinedRenderingPlugin;
use bevy::window::RawHandleWrapper;
use bevy::winit::WinitPlugin;
use rig_basics::orchestrator::{CanTalk, TalkKey};
use rig_harness::harness_protocol::Home;
use rig_harness::prelude::*;
use rig_ink::Genome;
use rig_nodes::{Op, Origin, Reader, Reject, Reply, Request, Row, RowKind, SessionRow, Target};
use rig_tui::TuiSurfacePlugin;
use serde::Deserialize;
use serde_json::{Value, json};

use self::ended::{Ended, Former, KEPT, Kept, Next, OFFERED, is_yes};
use crate::figure::Talk;
use crate::fox::{Look, Mood};
use crate::toy::{CanCall, Did, FoxWindow, Hers, KeyName, Shown, ToySystems};
use crate::{draws, face, system, toy};

/// How long it looks for what became of words, or for an answer, before it gives up.
const PATIENCE: Duration = Duration::from_secs(60);
/// How often it looks whether a session that was gone is there.
const AGAIN: Duration = Duration::from_secs(10);
/// How long the talk key is down when it is held and not only pressed.
const HOLD: Duration = Duration::from_millis(300);

/// Whom she is for, as the node has it, and what they are called.
#[derive(Clone, Debug, Default, PartialEq)]
struct Pick {
    revision: u64,
    target: Option<Target>,
    name: String,
    /// The fox of that session, as far as its node tells.
    fox: Genome,
    /// Whether that session was there when it was last asked for.
    reached: bool,
}

impl Pick {
    /// The fox of this target, of which its node told that or nothing. One that is known
    /// stays, and the first of all is for who has none.
    fn fox_of(&self, target: Option<&Target>, told: Option<Genome>) -> Genome {
        let session = |it: &Target| (it.node.clone(), it.session.clone());
        let same = self.target.as_ref().map(session) == target.map(session);
        let known = same.then(|| self.fox.clone());
        told.or(known).unwrap_or_default()
    }
}

/// What hears the person and speaks to them. Each call has a number.
pub trait Voice: Send + Sync + 'static {
    /// Opens the microphone, and stops what is spoken. What is said while it is `held` is one thing.
    fn open(&self, call: u64, held: bool);
    /// It was held, and goes on without that.
    fn stays(&self);
    /// Closes it, and what was said is for nobody.
    fn forget(&self);
    /// Closes it. What was said until then is still told.
    fn close(&self);
    /// Speaks what is new of an answer, which is `text` so far.
    fn say(&self, answer: u64, text: String, done: bool);
    fn hush(&self);
}

/// What a [`Voice`] tells.
pub enum Heard {
    /// Whether the microphone is open.
    Listens(bool),
    Said {
        call: u64,
        text: String,
    },
    /// Nothing more comes of that call.
    Over(u64),
    /// It is held, and there was no sound for so long that the release must be lost.
    Quiet(u64),
    Problem(String),
}

/// Something the person said, and whom they began it for.
struct Words {
    to: Pick,
    text: String,
    /// Its number if they spoke, and then the answer is spoken too.
    spoken: Option<u64>,
    /// What they said before and go on with now, as they only paused.
    before: Option<Sentence>,
    id: String,
    /// Told once it arrived, or may have.
    arrived: Sender<()>,
    /// They went on, so what comes of it is told with what they said then.
    goes_on: Arc<AtomicBool>,
    /// Who has ended, by which no answer comes any more.
    gone: Arc<Mutex<Option<Target>>>,
}

/// What was said last, as long as its answer is not over.
struct Sentence {
    to: Option<Target>,
    number: u64,
    id: String,
    arrived: Mutex<Receiver<()>>,
    goes_on: Arc<AtomicBool>,
}

enum News {
    Pick(Pick),
    /// What an agent does that has this computer.
    Computer(Option<Mood>),
    /// The session of this pick is not there.
    Gone(u64),
    /// Whether the one that is picked has ended for good, and who is there in its place.
    Ended(Option<(Former, Option<Next>)>),
    /// Words for this pick went to nobody, for this reason, and whether they were spoken.
    Unsent(Pick, String, bool, String),
    /// Something is no longer to be shown, or kept.
    Due,
    /// The node is there, or is not.
    Node(bool),
    /// An answer, to what was said while that one was picked.
    Answer(u64, String),
    /// What there is of the answer to spoken words, and whether that is all.
    Saying(u64, String, bool),
    /// Nothing more comes of what was said with this number.
    Over(u64),
    Heard(Heard),
    /// `rig-companion talk`.
    Pressed,
    /// The talk key, by a command of the desktop.
    Key(TalkKey),
    /// The screen is locked, or the computer goes to sleep: nobody is there to be heard.
    Locked,
    /// What became of words, or of a wish. Always told.
    Told(String),
    /// Words are on their way, or not any more.
    Busy(bool),
}

/// The node of this machine.
#[derive(Clone)]
struct Node(Home);

/// Why there is no reply.
enum Lost {
    /// Nothing left this process.
    Unsent(String),
    Unknown,
}

impl Node {
    /// Writes down words that went to nobody.
    fn put_aside(&self, text: &str) {
        let mut file = File::options();
        let file = file.create(true).append(true);
        let kept = file.open(self.0.node().join("not-sent.txt"));
        kept.and_then(|mut file| writeln!(file, "{text}")).ok();
    }

    fn open(&self, first: &Value) -> Result<BufReader<UnixStream>, Lost> {
        let unsent = |_| Lost::Unsent("the node of this machine does not run".to_owned());
        let stream = UnixStream::connect(self.0.node_socket()).map_err(unsent)?;
        let mut line = BufReader::new(stream);
        let sent = line.get_mut().write_all(format!("{first}\n").as_bytes());
        sent.map_err(|_| Lost::Unknown)?;
        Ok(line)
    }

    fn ask(&self, what: &Value) -> Result<Value, Lost> {
        let mut line = self.open(what)?;
        let wait = Some(Duration::from_secs(12));
        line.get_ref().set_read_timeout(wait).ok();
        let mut said = String::new();
        match line.read_line(&mut said) {
            Ok(1..) => serde_json::from_str(&said).map_err(|_| Lost::Unknown),
            _ => Err(Lost::Unknown),
        }
    }

    fn call(&self, Request { target, op }: &Request) -> Result<Reply, Lost> {
        let call =
            json!({"node":target.node,"session":target.session,"agent":target.agent,"op":op});
        let said = self.ask(&json!({ "call": call }))?;
        match said.get("error").and_then(Value::as_str) {
            Some("Unsent") => Err(Lost::Unsent("its machine is not connected".to_owned())),
            Some(_) => Err(Lost::Unknown),
            None => serde_json::from_value(said).map_err(|_| Lost::Unknown),
        }
    }

    /// What a person knows `target` as, its session's fox and whether that is there. Without
    /// its session it has only its ids for a name.
    fn knows(&self, target: &Target) -> (String, Option<Genome>, bool) {
        let asked = Target {
            session: String::new(),
            agent: String::new(),
            ..target.clone()
        };
        let sessions = self.call(&Request {
            target: asked,
            op: Op::Sessions,
        });
        let Ok(Reply::Sessions(sessions)) = sessions else {
            let name = format!("{} in {}", target.agent, target.session);
            return (name, None, false);
        };
        let names = SessionRow::names(&sessions);
        let mut all = sessions.iter().zip(names);
        let session = all.find(|(it, _)| it.id == target.session);
        let place = match target.node.as_str() {
            "local" => "here".to_owned(),
            node => {
                let known = self.ask(&json!({"status":true})).unwrap_or_default();
                let peers = known.get("peers").and_then(Value::as_array).cloned();
                let peers = peers.unwrap_or_default();
                let peer = peers.iter().find(|it| it.get(0) == Some(&json!(node)));
                let name = peer.and_then(|it| it.get(1)?.as_str());
                format!("on {}", name.unwrap_or("a machine that is gone"))
            }
        };
        let Some((session, name)) = session else {
            return (format!("{} {place}", target.agent), None, false);
        };
        let agent = session.agents.iter().find(|it| it.agent == target.agent);
        let title = agent.map_or(&target.agent, |it| &it.title);
        let fox = session.fox.as_ref();
        let fox = fox.and_then(|fox| Genome::new(&fox.name, &fox.genes));
        (format!("{title} in {name} {place}"), fox, true)
    }
}

/// Stays with the node, and tells whom she is for.
fn follow(node: &Node, tell: &impl Fn(News)) {
    #[derive(Deserialize)]
    struct Said {
        pick: Saved,
        computer: Option<String>,
        #[serde(default)]
        ended: Option<Former>,
        #[serde(default)]
        next: Option<Next>,
    }
    #[derive(Deserialize)]
    struct Saved {
        revision: u64,
        target: Option<Target>,
    }
    let mut last = Pick::default();
    loop {
        if let Ok(line) = node.open(&json!({"companion":true})) {
            for said in line.lines().map_while(Result::ok) {
                let Ok(said) = serde_json::from_str::<Said>(&said) else {
                    continue;
                };
                tell(News::Node(true));
                tell(News::Computer(said.computer.map(|mood| match &*mood {
                    "looking" => Mood::Looking,
                    "acting" => Mood::Acting,
                    "stopped" => Mood::Stopped,
                    _ => Mood::Thinking,
                })));
                let Saved { revision, target } = said.pick;
                if last.revision != revision || last.name.is_empty() {
                    let known = target.as_ref().map(|it| node.knows(it));
                    let (name, fox, reached) = known.unwrap_or_default();
                    last = Pick {
                        fox: last.fox_of(target.as_ref(), fox),
                        revision,
                        target,
                        name,
                        reached,
                    };
                    tell(News::Pick(last.clone()));
                }
                let next = said.next.map(|mut next| {
                    // Its title alone may be that of many.
                    let (name, fox, reached) = node.knows(&next.target);
                    if reached {
                        next.name = name;
                    }
                    next.fox = next.fox.or(fox.map(|fox| fox.name));
                    next
                });
                tell(News::Ended(said.ended.map(|it| (it, next))));
            }
        }
        tell(News::Node(false));
        sleep(Duration::from_millis(150));
    }
}

/// What the rows have of the answer to the words with this `id`: nothing of it, or what
/// was said so far. It ends where somebody else speaks.
fn answer(rows: &[Row], id: &str) -> Option<String> {
    let mut rows = rows
        .iter()
        .skip_while(|row| row.sent.as_deref() != Some(id));
    rows.next()?;
    let others = [RowKind::User, RowKind::Report, RowKind::Kept];
    let mine = rows.take_while(|row| !others.contains(&row.kind));
    let told = mine.filter(|row| matches!(row.kind, RowKind::Agent | RowKind::Notice));
    let told: Vec<_> = told.map(|row| row.text.as_str()).collect();
    Some(told.join("\n"))
}

/// Sends `words` once, and follows what becomes of them. Words without a receipt are
/// looked for, and never sent again.
fn say(node: &Node, words: &Words, tell: &impl Fn(News)) {
    let Words {
        to,
        text,
        spoken,
        before,
        id,
        arrived,
        goes_on,
        gone,
    } = words;
    let Some(target) = &to.target else { return };
    let told = |what: &str| tell(News::Told(format!("{}: {what}.\n\n> {text}", to.name)));
    let unsent = |why: &str| {
        let (text, spoken) = (text.clone(), spoken.is_some());
        tell(News::Unsent(to.clone(), text, spoken, why.to_owned()));
        tell(News::Gone(to.revision));
    };
    // One after the other, and the first may still be on its way.
    let has_arrived = |before: &&Sentence| {
        let arrived = before.arrived.lock();
        arrived.is_ok_and(|arrived| arrived.recv_timeout(PATIENCE).is_ok())
    };
    let before = before.as_ref().filter(has_arrived);
    if let Some(before) = before {
        before.goes_on.store(true, Ordering::Relaxed);
    }
    let op = Op::Submit {
        attached: Vec::new(),
        continues: before.map(|before| before.id.clone()),
        id: id.clone(),
        text: text.clone(),
        from: Origin::Person,
        queue: false,
    };
    crate::linux::toy::trace("say: sent");
    let sent = node.call(&Request {
        target: target.clone(),
        op,
    });
    crate::linux::toy::trace("say: has its receipt");
    let known = match sent {
        Ok(Reply::Accepted { .. }) => true,
        Ok(Reply::Rejected(Reject::Uncertain)) | Err(Lost::Unknown) => false,
        Ok(Reply::Rejected(Reject::Missing)) => return unsent("it is not there"),
        Ok(Reply::Rejected(why)) => return unsent(&format!("it was refused ({why:?})")),
        Ok(_) => false,
        Err(Lost::Unsent(why)) => return unsent(&why),
    };
    arrived.send(()).ok();
    let (mut reader, mut found, mut without) = (Reader::new(target.clone()), known, 0);
    let (begun, mut so_far) = (Instant::now(), String::new());
    while begun.elapsed() < PATIENCE {
        if goes_on.load(Ordering::Relaxed) {
            return;
        }
        if gone.lock().is_ok_and(|gone| *gone == to.target) {
            return told(match found {
                true => "it had that, and ended before it answered",
                false => "it ended, and it is not known whether that arrived",
            });
        }
        let asked = reader.next();
        let asks = Instant::now();
        let reply = node.call(&asked);
        if asks.elapsed() > Duration::from_millis(100) {
            crate::linux::toy::trace(&format!("say: a read took {:?}", asks.elapsed()));
        }
        if let Ok(reply) = reply {
            let read = !matches!(reply, Reply::Rejected(_));
            if reader.take(&asked, reply).is_none() {
                reader = Reader::new(target.clone());
            } else if let Some(said) = answer(reader.rows(), id) {
                found = true;
                let done = reader.turn().is_none() && !said.is_empty();
                if let Some(number) = spoken
                    && (done || said != so_far)
                {
                    crate::linux::toy::trace("say: reads something new");
                    tell(News::Saying(*number, said.clone(), done));
                    so_far.clone_from(&said);
                }
                if done {
                    return tell(News::Answer(to.revision, said));
                }
            } else if read && !found {
                // What was under way when the node went can still come for a moment.
                without += 1;
                if without > 20 {
                    return told(
                        "it is not known whether that arrived. Look there before you repeat it",
                    );
                }
            }
        }
        // Somebody waits for the first word.
        let pause = match spoken {
            Some(_) if so_far.is_empty() && begun.elapsed() < Duration::from_secs(5) => 20,
            Some(_) => 80,
            None => 250,
        };
        sleep(Duration::from_millis(pause));
    }
    told(match found {
        true => "it took that in, and there is no answer yet. Look there",
        false => "it is not known whether that arrived. Look there before you repeat it",
    });
}

/// Makes an agent like the one that is picked and turns to it, if nobody turned
/// elsewhere meanwhile.
fn start_fresh(node: &Node, pick: &Pick, tell: &impl Fn(News)) {
    let Some(target) = &pick.target else { return };
    let id = uuid::Uuid::new_v4().simple().to_string();
    let op = Op::NewAgent { id, birth: None };
    let made = node.call(&Request {
        target: target.clone(),
        op,
    });
    let Ok(Reply::Agent(made)) = made else {
        let why = "no new agent could be made, so this one stays";
        return tell(News::Told(format!("{}: {why}.", pick.name)));
    };
    let target = Target {
        agent: made.agent,
        ..target.clone()
    };
    // Once it has ended, nobody else knows what it was called.
    let (name, ..) = node.knows(&target);
    let turned =
        node.ask(&json!({"set_pick":{"revision":pick.revision,"target":target,"name":name}}));
    if turned.is_ok_and(|said| said.get("error").is_some()) {
        let why = "a new agent is there, and you had turned elsewhere by then";
        tell(News::Told(format!("{}: {why}.", pick.name)));
    }
}

#[derive(Resource)]
struct Mind {
    node: Node,
    news: Mutex<Receiver<News>>,
    tell: Sender<News>,
    pick: Pick,
    /// Whom the line is for, while it is open.
    line: Option<Pick>,
    said: Option<String>,
    computer: Option<Mood>,
    /// Unknown until the node answers or the connection fails.
    online: Option<bool>,
    busy: usize,
    voice: Option<Box<dyn Voice>>,
    /// Whom each call is for, until nothing more comes of it.
    calls: BTreeMap<u64, Pick>,
    /// The call whose microphone is open, or about to be.
    call: Option<u64>,
    /// Those for which the talk key is held, or she is, and not only tapped.
    held: BTreeSet<u64>,
    sentence: Option<Sentence>,
    /// The one that is picked, if it has ended for good.
    ended: Option<Ended>,
    /// The target of that, for those who wait for its answer.
    gone: Arc<Mutex<Option<Target>>>,
    kept: Kept,
    /// Counts what ends an earlier look for a session that was gone.
    looking: Arc<AtomicU64>,
    listens: bool,
    /// Since when the talk key is down, if that opened it.
    since: Option<Instant>,
    /// Whether there was something to end as it went down, and whether that was an open microphone.
    ends: bool,
    was_open: bool,
    /// Whether a short press opens the microphone until the next one.
    toggles: bool,
    /// How many calls and words there were.
    count: u64,
    /// The words whose answer is spoken.
    aloud: Option<u64>,
    /// For a test: each thing there was to see.
    log: Option<File>,
    logged: Value,
}

impl Drop for Mind {
    fn drop(&mut self) {
        // Nobody is there any more to choose for whom they are.
        if let Some((text, _)) = self.kept.take() {
            self.node.put_aside(&text);
        }
    }
}

impl Mind {
    /// Does `work` on a thread of its own, as the node can take its time.
    fn starts(&self, wake: &Wake, work: impl FnOnce(&Node, &dyn Fn(News)) + Send + 'static) {
        let (node, tell, wake) = (self.node.clone(), self.tell.clone(), wake.clone());
        thread::spawn(move || {
            let tell = |news| {
                tell.send(news).ok();
                wake.wake();
            };
            tell(News::Busy(true));
            work(&node, &tell);
            tell(News::Busy(false));
        });
    }

    /// Tells once the session that is picked is there again, unless another one is by then.
    fn looks_again(&self, wake: &Wake) {
        let (node, tell, wake) = (self.node.clone(), self.tell.clone(), wake.clone());
        let (looking, mut pick) = (self.looking.clone(), self.pick.clone());
        let turn = looking.fetch_add(1, Ordering::Relaxed) + 1;
        thread::spawn(move || {
            let Some(target) = pick.target.clone() else {
                return;
            };
            loop {
                sleep(AGAIN);
                if looking.load(Ordering::Relaxed) != turn {
                    return;
                }
                let (name, fox, reached) = node.knows(&target);
                if reached && looking.load(Ordering::Relaxed) == turn {
                    pick.fox = pick.fox_of(Some(&target), fox);
                    (pick.name, pick.reached) = (name, true);
                    tell.send(News::Pick(pick)).ok();
                    return wake.wake();
                }
            }
        });
    }

    /// The talk key went down: a call begins, for whom is picked now, or ends.
    fn press(&mut self, there: bool, down: Option<Instant>) {
        if self.call.is_some() {
            return self.hang_up();
        }
        let Some(voice) = self.voice.as_ref().filter(|_| there) else {
            return;
        };
        if self.pick.target.is_none() {
            self.said = Some("There is no agent yet.".to_owned());
            return;
        }
        self.count += 1;
        (self.call, self.since, self.aloud) = (Some(self.count), down, None);
        self.calls.insert(self.count, self.pick.clone());
        if down.is_some() {
            self.held.insert(self.count);
        }
        self.said = None;
        voice.open(self.count, down.is_some());
    }

    /// Follows the talk key as its setting has it: she listens for as long as it is down, and a short
    /// press ends what goes on, or opens the microphone until the next one.
    fn follow(&mut self, key: TalkKey, there: bool, name: Option<&str>) {
        match key {
            TalkKey::Down(at) => {
                self.ends = self.call.is_some() || self.aloud.is_some();
                self.was_open = self.call.is_some();
                match self.was_open && !self.toggles {
                    true => self.since = Some(at),
                    false => self.press(there, Some(at)),
                }
            }
            TalkKey::Up(at) => {
                let Some(since) = self.since.take() else {
                    return;
                };
                if self.was_open || at.duration_since(since) >= HOLD {
                    self.hang_up();
                } else if self.toggles {
                    self.stays_open();
                } else if self.call.take().is_some() {
                    if let Some(voice) = &self.voice {
                        voice.forget();
                    }
                    if !self.ends {
                        let key = name.unwrap_or("the key");
                        self.said = Some(format!("Hold {key} while you speak."));
                    }
                }
            }
        }
    }

    /// The call goes on without anything that is held.
    fn stays_open(&mut self) {
        self.since = None;
        let Some(call) = self.call else { return };
        self.held.remove(&call);
        if let Some(voice) = &self.voice {
            voice.stays();
        }
    }

    fn hang_up(&mut self) {
        if let (Some(_), Some(voice)) = (self.call.take(), &self.voice) {
            voice.close();
        }
        self.since = None;
    }

    fn hush(&mut self) {
        self.aloud = None;
        if let Some(voice) = &self.voice {
            voice.hush();
        }
    }

    /// The voice, if the answer of this number is the one to be spoken.
    fn mouth(&self, number: u64) -> Option<&dyn Voice> {
        let voice = self.voice.as_deref();
        voice.filter(|_| self.aloud == Some(number))
    }

    /// Looks again at what is shown and kept, after this long.
    fn comes_due(&self, wake: &Wake, after: Duration) {
        let (tell, wake) = (self.tell.clone(), wake.clone());
        thread::spawn(move || {
            sleep(after + Duration::from_millis(50));
            tell.send(News::Due).ok();
            wake.wake();
        });
    }

    /// Shows again that the one that is picked has ended, and who is next.
    fn offers(&mut self, wake: &Wake) {
        if let Some(ended) = &mut self.ended {
            ended.offer();
            self.comes_due(wake, OFFERED);
        }
    }

    /// Asks somebody who speaks whether the next one it is.
    fn asks_aloud(&mut self, wake: &Wake, held: bool) {
        self.offers(wake);
        self.count += 1;
        let (number, kept) = (self.count, &self.kept);
        let asks = self.ended.as_mut().map(|ended| ended.asks(kept, held));
        if let (Some(asks), Some(voice)) = (asks, &self.voice) {
            voice.hush();
            self.aloud = Some(number);
            voice.say(number, asks, true);
        }
    }

    /// Keeps words for the one that has ended until the person chose somebody else.
    fn keeps(&mut self, wake: &Wake, text: String, spoken: bool) {
        self.kept.keep(text, spoken);
        self.comes_due(wake, KEPT);
        self.offers(wake);
    }

    /// Tells those who wait for an answer of `target` that none will come.
    fn is_gone(&self, target: Option<Target>) {
        if let Ok(mut gone) = self.gone.lock() {
            *gone = target;
        }
    }

    /// The person takes the offer. Whoever turned elsewhere meanwhile is not turned back.
    fn takes_next(&mut self, wake: &Wake) {
        let next = self.ended.as_ref().and_then(|ended| ended.next.clone());
        let Some(Next { target, .. }) = next else {
            return;
        };
        let revision = self.pick.revision;
        self.starts(wake, move |node, _| {
            node.ask(&json!({"set_pick":{"revision":revision,"target":target}}))
                .ok();
        });
    }

    /// Sends what the person said or wrote.
    fn sends(&mut self, wake: &Wake, to: Pick, text: String, is_spoken: bool, held: bool) {
        if self.ended.is_some() && to.revision == self.pick.revision {
            let taken = (self.ended.as_ref()).is_some_and(|ended| ended.is_taken_by(&text, held));
            if is_spoken && taken {
                return self.takes_next(wake);
            }
            // A yes that nobody asked for is no words for anybody.
            if !(is_spoken && is_yes(&text)) {
                self.keeps(wake, text, is_spoken);
            }
            if is_spoken {
                self.asks_aloud(wake, held);
            }
            return;
        }
        self.hush();
        self.count += 1;
        let spoken = is_spoken.then_some(self.count);
        if to.revision == self.pick.revision {
            self.aloud = spoken;
        }
        let (arrived, arrives) = channel();
        let words = Words {
            before: (self.sentence.take()).filter(|before| is_spoken && before.to == to.target),
            id: uuid::Uuid::new_v4().to_string(),
            goes_on: Arc::default(),
            gone: self.gone.clone(),
            arrived,
            to,
            text,
            spoken,
        };
        self.sentence = spoken.map(|number| Sentence {
            to: words.to.target.clone(),
            number,
            id: words.id.clone(),
            arrived: Mutex::new(arrives),
            goes_on: words.goes_on.clone(),
        });
        self.starts(wake, move |node, tell| {
            say(node, &words, &tell);
            if let Some(number) = words.spoken {
                tell(News::Over(number));
            }
        });
    }

    fn hears(&mut self, wake: &Wake, heard: Heard) {
        match heard {
            Heard::Listens(open) => {
                if let Some(since) = self.since.filter(|_| open) {
                    let after = since.elapsed().as_millis();
                    bevy_log::info!(
                        "voice: what is said is kept from {after} ms after the key went down"
                    );
                }
                self.listens = open;
            }
            Heard::Quiet(call) => {
                if self.call == Some(call) {
                    self.hang_up();
                    self.said =
                        Some("I heard nothing for a while, so I stopped listening.".to_owned());
                }
            }
            Heard::Said { call, text } => {
                if let Some(to) = self.calls.get(&call).cloned() {
                    self.said = None;
                    self.sends(wake, to, text, true, self.held.contains(&call));
                }
            }
            Heard::Over(call) => {
                self.calls.remove(&call);
                self.held.remove(&call);
                self.call.take_if(|now| *now == call);
            }
            Heard::Problem(why) => self.said = Some(format!("Voice: {why}.")),
        }
    }

    /// Whom she is now: while a line is open or the microphone is, whom that is for.
    fn whose(&self) -> &Pick {
        let call = self.call.and_then(|call| self.calls.get(&call));
        self.line.as_ref().or(call).unwrap_or(&self.pick)
    }

    fn look(&self) -> Look {
        let mood = match self.computer.filter(|_| self.line.is_none()) {
            _ if self.listens => Mood::Listening,
            Some(mood) => mood,
            None if self.busy > 0 && self.line.is_none() => Mood::Thinking,
            None => Mood::Resting,
        };
        let call = self.call.filter(|_| self.listens);
        let call = call.and_then(|call| self.calls.get(&call));
        let to = self.line.as_ref().or(call);
        let to = to.map(|to| format!("To {}", to.name));
        let away = "The node of this machine does not run. Nothing can be sent.";
        let away = (self.online == Some(false)).then(|| away.to_owned());
        let ended = self.ended.as_ref();
        let ended = ended.filter(|_| to.is_none() && self.online != Some(false));
        let ended = ended.and_then(|ended| ended.says(&self.kept));
        let said = [to, away, self.said.clone(), ended].into_iter().flatten();
        let said = said.collect::<Vec<_>>().join("\n\n");
        Look {
            mood,
            talk: match self.since {
                _ if !self.listens => Talk::None,
                None if self.call.is_some() => Talk::Open,
                // Or it is about to close.
                _ => Talk::Held,
            },
            reached: self.online.unwrap_or(true)
                && self.ended.is_none()
                && (self.whose().target.is_none() || self.whose().reached),
            hears: self.computer.is_none(),
            number: None,
            waits: self
                .ended
                .as_ref()
                .is_some_and(|ended| ended.next.is_some()),
            line: self.line.is_some(),
            said: Some(said).filter(|said| !said.is_empty()),
        }
    }
}

fn see(
    mut mind: ResMut<Mind>,
    mut did: MessageReader<Did>,
    mut keys: MessageReader<TalkKey>,
    there: Query<(), (With<FoxWindow>, With<RawHandleWrapper>)>,
    wake: Res<Wake>,
    mut shown: ResMut<Shown>,
    mut hers: ResMut<Hers>,
    key_name: Res<KeyName>,
) {
    let mind = &mut *mind;
    let there = !there.is_empty();
    if !there {
        // Nobody could see that the microphone is open.
        mind.hang_up();
    }
    let name = key_name.0.as_deref();
    for key in keys.read() {
        mind.follow(*key, there, name);
    }
    let news: Vec<_> = match mind.news.get_mut() {
        Ok(news) => news.try_iter().collect(),
        Err(_) => Vec::new(),
    };
    for news in news {
        match news {
            News::Pick(pick) => {
                mind.looking.fetch_add(1, Ordering::Relaxed);
                // What the one before said is not shown any more.
                // Not as it is known for the first time.
                if mind.pick.revision != pick.revision && mind.pick.target.is_some() {
                    mind.said = None;
                    mind.hang_up();
                    mind.hush();
                }
                let chosen = mind.pick.revision != pick.revision;
                mind.pick = pick;
                if chosen {
                    mind.ended = None;
                    if let Some((text, spoken)) = mind.kept.take() {
                        mind.sends(&wake, mind.pick.clone(), text, spoken, false);
                    }
                }
                if mind.pick.target.is_some() && !mind.pick.reached {
                    mind.looks_again(&wake);
                }
            }
            News::Gone(revision) => {
                if revision == mind.pick.revision && mind.pick.reached {
                    mind.pick.reached = false;
                    mind.looks_again(&wake);
                }
            }
            News::Ended(None) => {
                mind.is_gone(None);
                mind.ended = None;
            }
            News::Ended(Some((former, next))) => match &mut mind.ended {
                Some(ended) => (ended.former, ended.next) = (former, next),
                None => {
                    mind.hang_up();
                    mind.is_gone(mind.pick.target.clone());
                    mind.ended = Some(Ended::new(former, next));
                    mind.comes_due(&wake, OFFERED);
                }
            },
            News::Unsent(to, text, spoken, _)
                if mind.ended.is_some() && to.revision == mind.pick.revision =>
            {
                mind.keeps(&wake, text, spoken);
            }
            News::Unsent(to, text, _, why) => {
                mind.node.put_aside(&text);
                mind.said = Some(format!("{}: not sent, as {why}.\n\n> {text}", to.name));
            }
            News::Due => {
                for text in mind.kept.expire() {
                    mind.node.put_aside(&text);
                }
            }
            News::Computer(mood) => mind.computer = mood,
            News::Node(there) => mind.online = Some(there),
            News::Answer(revision, said) if revision == mind.pick.revision => {
                mind.said = Some(said);
            }
            News::Answer(..) => {}
            News::Saying(number, text, done) => {
                if let Some(voice) = mind.mouth(number) {
                    voice.say(number, text, done);
                }
            }
            News::Over(number) => {
                mind.sentence.take_if(|last| last.number == number);
            }
            News::Heard(heard) => mind.hears(&wake, heard),
            News::Pressed => mind.press(there, None),
            News::Key(key) => mind.follow(key, there, name),
            News::Locked => mind.hang_up(),
            News::Told(said) => mind.said = Some(said),
            News::Busy(true) => mind.busy += 1,
            News::Busy(false) => mind.busy = mind.busy.saturating_sub(1),
        }
    }
    for did in did.read() {
        crate::linux::toy::trace(&format!("{did:?}"));
        if let Some(log) = &mut mind.log {
            let at = std::time::UNIX_EPOCH
                .elapsed()
                .unwrap_or_default()
                .as_millis();
            writeln!(log, "{}", json!({"did":format!("{did:?}"),"at":at})).ok();
        }
        match did {
            Did::Called if mind.pick.target.is_none() => {
                mind.said = Some("There is no agent yet.".to_owned());
            }
            // While she listens that is the way to close the microphone, and no more.
            Did::Called if mind.call.is_some() => mind.hang_up(),
            Did::Called if mind.ended.is_some() => {
                let seen = mind
                    .look()
                    .said
                    .is_some_and(|said| said.contains(" has ended"));
                match &mind.ended {
                    Some(Ended { next: Some(_), .. }) if seen => mind.takes_next(&wake),
                    _ => mind.offers(&wake),
                }
            }
            Did::Called => mind.line = Some(mind.pick.clone()),
            Did::Stays => mind.stays_open(),
            Did::Wrote(text) => {
                let (to, text) = (mind.line.take(), text.as_deref().map(str::trim));
                mind.said = None;
                match (to, text.filter(|text| !text.is_empty())) {
                    (Some(to), Some("/fresh")) => {
                        mind.starts(&wake, move |node, tell| start_fresh(node, &to, &tell));
                    }
                    (Some(to), Some(text)) => {
                        mind.sends(&wake, to, text.to_owned(), false, false);
                    }
                    _ => {}
                }
            }
        }
    }
    let look = mind.look();
    let fox = mind.whose().fox.clone();
    if let Some(log) = &mut mind.log {
        let Look {
            mood,
            line,
            said,
            talk,
            reached,
            ..
        } = &look;
        let (pick, name) = (&mind.pick.target, &mind.pick.name);
        let mood = format!("{mood:?}");
        let talk = format!("{talk:?}");
        let seen = json!({"talk":talk,"reached":reached,"fox":fox.name,"mood":mood,"line":line,"said":said,"pick":pick,"name":name});
        if mind.logged != seen {
            writeln!(log, "{seen}").ok();
            mind.logged = seen;
        }
    }
    if !mind.listens || mind.call.is_some() {
        hers.set_if_neq(Hers(fox));
    }
    shown.set_if_neq(Shown(look));
}

/// Where `rig-companion talk` tells her of a press. Only this person can reach it.
fn door(home: &Home) -> PathBuf {
    home.node().join("companion.sock")
}

/// Does `what` with the talk key of the companion that is there: `talk`, or `down` and `up`.
///
/// # Errors
/// When there is none.
pub fn press(home: &Home, what: &str) -> std::io::Result<()> {
    UnixStream::connect(door(home))?.write_all(format!("{what}\n").as_bytes())
}

/// Tells of each press.
fn open_door(home: &Home, pressed: impl Fn(&str) + Send + 'static) {
    let path = door(home);
    // That of one that is gone, as this one has the fox's place.
    std::fs::remove_file(&path).ok();
    let Ok(listener) = UnixListener::bind(&path) else {
        bevy_log::warn!("no `rig-companion talk`: {} cannot be used", path.display());
        return;
    };
    thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            stream.set_read_timeout(Some(Duration::from_secs(1))).ok();
            let mut said = String::new();
            let read = BufReader::new(stream).read_line(&mut said);
            let said = said.trim_end();
            if read.is_ok() && ["talk", "down", "up"].contains(&said) {
                pressed(said);
            }
        }
    });
}

/// Gives what hears and speaks, which tells by what it is given.
type Opens = Box<dyn FnOnce(Box<dyn Fn(Heard) + Send>) -> Result<Box<dyn Voice>, String> + Send>;

/// And whether a short press of the talk key opens the microphone until the next one.
struct CompanionPlugin(Home, Mutex<Option<Opens>>, bool);

impl Plugin for CompanionPlugin {
    fn build(&self, _: &mut App) {}

    /// Once Bevy's renderer is there.
    fn finish(&self, app: &mut App) {
        toy::body::add(app);
        system::toy::add(app);
        let (tell, news) = channel();
        let log = std::env::var_os("COMPANION_LOG").filter(|_| cfg!(feature = "companion-trial"));
        let wake = app.world().resource::<Wake>().clone();
        let opens = self.1.lock().ok().and_then(|mut opens| opens.take());
        let (heard, wakes) = (tell.clone(), wake.clone());
        let voice = opens.map(|opens| {
            opens(Box::new(move |it| {
                heard.send(News::Heard(it)).ok();
                wakes.wake();
            }))
        });
        let (voice, silent) = match voice.transpose() {
            Ok(voice) => (voice, None),
            Err(why) => (None, Some(format!("There is no voice: {why}."))),
        };
        if voice.is_some() {
            app.insert_resource(CanTalk).insert_resource(CanCall);
        }
        let mind = Mind {
            node: Node(self.0.clone()),
            news: Mutex::new(news),
            tell: tell.clone(),
            pick: Pick::default(),
            line: None,
            said: silent,
            computer: None,
            online: None,
            busy: 0,
            voice,
            calls: BTreeMap::new(),
            call: None,
            held: BTreeSet::new(),
            sentence: None,
            ended: None,
            gone: Arc::default(),
            kept: Kept::default(),
            looking: Arc::default(),
            listens: false,
            since: None,
            ends: false,
            was_open: false,
            toggles: self.2,
            count: 0,
            aloud: None,
            log: log.and_then(|path| File::options().create(true).append(true).open(path).ok()),
            logged: Value::Null,
        };
        let resting = mind.look();
        app.insert_resource(Shown(resting))
            .insert_resource(mind)
            .add_message::<Did>()
            .configure_sets(Update, ToySystems::Face)
            .configure_sets(PostUpdate, ToySystems::Body)
            .configure_sets(Last, ToySystems::System)
            .add_systems(Update, (see, appear).chain().in_set(ToySystems::Face));
        let (node, home) = (Node(self.0.clone()), self.0.clone());
        thread::spawn(move || {
            // A session's own fox goes first, as long as it is there.
            let _only = loop {
                match face::alone(&system::Host::own()) {
                    Some(only) => break only,
                    None => sleep(Duration::from_secs(1)),
                }
            };
            let (pressed, wakes) = (tell.clone(), wake.clone());
            open_door(&home, move |what| {
                let news = match what {
                    "down" => News::Key(TalkKey::Down(Instant::now())),
                    "up" => News::Key(TalkKey::Up(Instant::now())),
                    _ => News::Pressed,
                };
                pressed.send(news).ok();
                wakes.wake();
            });
            let (locked, wakes) = (tell.clone(), wake.clone());
            crate::linux::toy::tell_locks(move || {
                locked.send(News::Locked).ok();
                wakes.wake();
            });
            follow(&node, &|news| {
                tell.send(news).ok();
                wake.wake();
            });
        });
        rig_tui::bind_input_keys(app);
    }
}

/// She comes once the node said whom she is for, or is not there. By then a session
/// that has this computer took its own fox away.
fn appear(mut mind: ResMut<Mind>, mut there: Local<bool>, mut commands: Commands) {
    if !*there && (mind.online.is_some() || !mind.pick.name.is_empty()) {
        *there = true;
        commands.spawn((face::surface(), FoxWindow));
        if let Some(log) = &mut mind.log {
            writeln!(log, "{}", json!({"appears":true})).ok();
        }
    }
}

/// Shows her for the node in `home`, until the desktop or a signal ends it. With `toggles` a short press
/// of the talk key opens the microphone until the next one. She hears
/// and speaks with what `opens` gives. None where nothing can draw her.
pub fn run(
    home: &Home,
    toggles: bool,
    opens: impl FnOnce(Box<dyn Fn(Heard) + Send>) -> Result<Box<dyn Voice>, String> + Send + 'static,
) -> Option<AppExit> {
    let mut app = App::new();
    app.add_plugins(HeadlessPlugins);
    let renderer = bevy_tasks::block_on(draws::renderer())?;
    let plugins = rig_tui::window_plugins(None, renderer)
        .disable::<WinitPlugin>()
        .disable::<PipelinedRenderingPlugin>();
    // All that she hears of wakes her.
    app.insert_resource(LongestSleep(toy::REST))
        .insert_resource(system::toy::KeptIn(home.node().join("fox-places")));
    app.add_plugins((
        plugins,
        TuiSurfacePlugin,
        CompanionPlugin(home.clone(), Mutex::new(Some(Box::new(opens))), toggles),
    ));
    // A signal. There is no session here whose calls would have to end first.
    app.add_observer(|_: On<Exit>, mut exits: MessageWriter<AppExit>| {
        exits.write(AppExit::Success);
    });
    Some(rig_harness::run(app))
}

/// A person's mouse and keyboard for a test, which stay plugged in. Each line it reads
/// is a click at a place, a key or a text.
#[cfg(feature = "companion-trial")]
pub fn hand() -> Result<(), String> {
    use std::fs;

    use crate::input::{Button, Input, chord};

    let dir = std::env::temp_dir().join(format!("hand-{}", std::process::id()));
    fs::create_dir_all(&dir).map_err(|why| why.to_string())?;
    let hands = system::Host::own().hands(&dir)?;
    let mut input = Input::new(hands, [1280, 720], None);
    for line in std::io::stdin().lines().map_while(Result::ok) {
        match line.split_once(' ') {
            Some(("click", at)) => {
                let at: Vec<u32> = at.split(' ').filter_map(|it| it.parse().ok()).collect();
                let at = <[u32; 2]>::try_from(at).map_err(|_| "no place".to_owned())?;
                input.click(at, Button::Left, 1)?;
            }
            Some(("slide", way)) => {
                let way: Vec<u32> = way.split(' ').filter_map(|it| it.parse().ok()).collect();
                let way = <[u32; 4]>::try_from(way).map_err(|_| "no way".to_owned())?;
                let [x, y, to_x, to_y] = way;
                input.slide([x, y], [to_x, to_y])?;
            }
            Some(("key", key)) => input.press(&chord(key)?, 50)?,
            Some(("text", text)) => input.type_text(text, 20)?,
            _ => return Err("no such thing".to_owned()),
        }
        println!("done");
    }
    Ok(())
}
