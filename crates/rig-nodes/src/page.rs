//! What stands between the links and a page that shows agents. It tells the
//! page what to show, takes what the page asks for, and keeps all that must
//! outlive the page: cursors, drafts, and the messages on their way. It has no
//! clock and no network, so a shell in any engine runs it.
//!
//! ```
//! use rig_nodes::{Action, Page};
//!
//! let mut page = Page::default();
//! page.machines(vec![("its id".to_owned(), "laptop".to_owned())]);
//! page.round();
//! assert_eq!(page.asks().len(), 1, "for the agents of the session");
//! ```

use std::collections::BTreeMap;
use std::mem::take;

use serde::{Deserialize, Serialize};

use crate::{
    AgentRow, AgentState, Change, Cursor, MAX_REQUEST, Op, Origin, Reader, Reject, Reply, Request,
    Row, Target,
};

#[cfg(test)]
mod tests;

/// The most of one row that is fetched for the page.
const LONGEST: usize = 8 * 1024 * 1024;
/// The most the page can keep with a conversation as its place.
const PLACE: usize = 100;
/// Room for the target of a request, before it is known.
const TARGET: usize = 1024;
/// The letters of a machine's id. A link names the machine by it, and not by its
/// pairing, which is shorter.
const ID: usize = 64;

/// What a page can ask. `target` is a key that it was told. `Companion` has the
/// fox and the voice talk to that agent.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(tag = "t", rename_all = "snake_case", deny_unknown_fields)]
pub enum Action {
    /// With `queue` a busy agent gets it after its turn. With `again` it was sent
    /// before, and nobody knows what came of it.
    Prompt {
        target: String,
        text: String,
        #[serde(default)]
        queue: bool,
        #[serde(default)]
        again: bool,
    },
    /// The person needs the message `id` no more, of which nothing else comes.
    Dismiss {
        target: String,
        id: String,
    },
    Draft {
        target: String,
        text: String,
    },
    Show {
        target: String,
    },
    /// `turn` is the one that the person saw, as [`Agent::turn`] has it.
    Stop {
        target: String,
        turn: String,
    },
    Place {
        target: String,
        at: String,
    },
    Older {
        target: String,
    },
    Whole {
        target: String,
        id: String,
    },
    Companion {
        target: String,
    },
}

/// What a page is told.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(tag = "t", rename_all = "snake_case")]
pub enum Tell {
    /// The machines and their agents.
    World {
        nodes: Vec<Machine>,
        agents: Vec<Agent>,
        /// Whom the person talks to.
        companion: Option<String>,
    },
    /// The conversation to show. `first` rows are above `rows`.
    Chat {
        target: Option<String>,
        draft: String,
        place: String,
        first: usize,
        rows: Vec<Row>,
        pending: Vec<Message>,
    },
    /// In place of all from `at` on, counted from the first row the page has.
    Rows {
        target: String,
        at: usize,
        rows: Vec<Row>,
    },
    /// To go above the rows of `target`, of which `first` are missing then.
    Older {
        target: String,
        first: usize,
        rows: Vec<Row>,
    },
    /// All of a row that was cut, or `why` not.
    Whole {
        target: String,
        id: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        row: Option<Row>,
        #[serde(skip_serializing_if = "Option::is_none")]
        why: Option<String>,
    },
    /// The messages that are not among the rows yet.
    Pending {
        target: String,
        pending: Vec<Message>,
    },
    /// What came of the message `id` is known, so it need not be sent again.
    Settled {
        id: String,
    },
    Notice {
        level: &'static str,
        text: String,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Machine {
    pub name: String,
    /// Why it cannot be read now.
    pub why: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Agent {
    pub target: String,
    pub node: String,
    pub name: String,
    pub status: String,
    pub state: &'static str,
    pub busy: bool,
    /// The turn that runs, to stop it. Of an agent that is not read it is not known.
    pub turn: Option<String>,
    /// Whether this may have changed since.
    pub old: bool,
}

/// A message that is not among the rows yet.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Message {
    pub id: String,
    pub text: String,
    pub state: Sending,
    pub why: Option<String>,
}

/// What the person wrote to an agent that is not with it: what is typed, and the
/// messages that were refused or are uncertain. They stay until they are
/// dismissed, and do not go out by themselves.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Words {
    /// The name of the agent, for when it is gone.
    pub name: String,
    pub draft: String,
    pub kept: Vec<Message>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Sending {
    Sending,
    /// It did not happen.
    Refused,
    /// It may have happened.
    Unknown,
}

/// Why there is no reply.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lost {
    /// Nothing of the request left.
    Unsent,
    /// It may have arrived.
    Unknown,
}

fn why(reject: &Reject) -> &'static str {
    match reject {
        Reject::Denied => "not allowed",
        Reject::Conflict => "already used for something else",
        Reject::Stale => "out of date",
        Reject::Busy => "it has too much to do",
        Reject::Missing => "no longer there",
        Reject::Invalid => "not understood",
        Reject::Uncertain => "it may have happened",
        Reject::Unsaved => "the session cannot save anything now",
    }
}

/// For who wants all of a row of an agent that cannot be read any more.
fn no_whole(target: String, id: String) -> Tell {
    Tell::Whole {
        target,
        id,
        row: None,
        why: Some("no longer there".to_owned()),
    }
}

fn list(node: &str) -> Request {
    let target = Target {
        node: node.to_owned(),
        session: String::new(),
        agent: String::new(),
    };
    let op = Op::List;
    Request { target, op }
}

fn hash(words: &[&str]) -> u64 {
    let bytes = words.iter().flat_map(|word| word.bytes().chain([0]));
    bytes.fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// How the keys of the agents of the machine `node` begin.
fn prefix(node: &str) -> String {
    format!("k{:016x}", hash(&[node]))
}

/// The key of an agent for the page. It says nothing, and is the same one after a
/// restart.
fn key(target: &Target) -> String {
    let hash = hash(&[&target.node, &target.session, &target.agent]);
    format!("{}{hash:016x}", prefix(&target.node))
}

/// Whether `key` looks like one that [`key`] made.
fn is_key(key: &str) -> bool {
    let hex = key.strip_prefix('k').unwrap_or_default();
    hex.len() == 32 && hex.bytes().all(|byte| byte.is_ascii_hexdigit())
}

/// A machine, of which one session can be reached. It is asked one question at a
/// time.
struct Session {
    node: String,
    /// Empty until it is known.
    session: String,
    name: String,
    why: Option<String>,
    /// Whether its agents are to be read.
    list: bool,
    /// The question it has not answered.
    under: Option<Request>,
    /// It was busy or out of reach, so it is not asked before the next round.
    rests: bool,
}

/// The same with what is needed to send it again.
struct Sent {
    id: String,
    /// `None` for one that was never sent. Of an agent that is coming it is without
    /// the target.
    request: Option<Request>,
    text: String,
    state: Sending,
    why: Option<String>,
    /// Whether a try may have arrived. It is tried again, with the same id.
    lost: bool,
    /// The rows have it from here on.
    through: Option<Cursor>,
}

impl Sent {
    /// Nothing more comes of it, and it is not sent again.
    fn is_over(&self) -> bool {
        self.state != Sending::Sending && !self.lost
    }

    fn told(&self) -> Message {
        Message {
            id: self.id.clone(),
            text: self.text.clone(),
            state: self.state,
            why: self.why.clone(),
        }
    }

    /// One that is over.
    fn kept(message: Message) -> Self {
        Self {
            id: message.id,
            request: None,
            text: message.text,
            state: message.state,
            why: message.why,
            lost: false,
            through: None,
        }
    }
}

/// A row that is fetched whole.
struct Whole {
    id: String,
    at: Cursor,
    text: String,
}

/// An agent.
struct View {
    key: String,
    target: Target,
    name: String,
    row: Option<AgentRow>,
    /// It is not in the list any more, and stays for the person's own words.
    gone: bool,
    /// Its machine has not said yet whether it has it. It is gone as well until then.
    coming: bool,
    reader: Reader,
    /// What to ask for: what is new, older rows, and all of some, one by one.
    read: bool,
    older: bool,
    whole: Vec<Whole>,
    draft: String,
    place: String,
    sent: Vec<Sent>,
    why: Option<String>,
}

impl View {
    fn new(key: String, target: Target, name: String) -> Self {
        Self {
            key,
            reader: Reader::new(target.clone()),
            target,
            name,
            row: None,
            gone: false,
            coming: false,
            read: false,
            older: false,
            whole: Vec::new(),
            draft: String::new(),
            place: String::new(),
            sent: Vec::new(),
            why: None,
        }
    }

    /// One that is not there, of which only the `words` of the person are.
    fn lost(key: String, words: Words) -> Self {
        let target = Target {
            node: String::new(),
            session: String::new(),
            agent: String::new(),
        };
        let name = match words.name.is_empty() {
            true => "an agent".to_owned(),
            false => words.name,
        };
        Self {
            gone: true,
            draft: words.draft,
            sent: words.kept.into_iter().map(Sent::kept).collect(),
            ..Self::new(key, target, name)
        }
    }

    fn is_on(&self, node: &str) -> bool {
        self.target.node == node
    }

    fn is_in(&self, session: &Session) -> bool {
        self.is_on(&session.node)
    }

    /// Drops what was read of it.
    fn forget(&mut self, tells: &mut Vec<Tell>) {
        self.reader = Reader::new(self.target.clone());
        (self.gone, self.row, self.why) = (true, None, None);
        (self.read, self.older) = (false, false);
        let wanted = take(&mut self.whole).into_iter();
        tells.extend(wanted.map(|it| no_whole(self.key.clone(), it.id)));
    }

    /// The turn that runs, by a name that no other has, also after a restart.
    fn turn(&self) -> Option<String> {
        let (at, turn) = (self.reader.at()?, self.reader.turn()?);
        Some(format!("{} {turn}", at.run))
    }

    fn tell_pending(&self) -> Tell {
        Tell::Pending {
            target: self.key.clone(),
            pending: self.pending(),
        }
    }

    fn pending(&self) -> Vec<Message> {
        self.sent.iter().map(Sent::told).collect()
    }

    /// Drops the messages that the rows have by now.
    fn settle(&mut self) {
        let Some(at) = self.reader.at() else { return };
        self.sent.retain(|sent| {
            let through = sent.through.as_ref();
            through.is_none_or(|through| through.run == at.run && through.at > at.at)
        });
    }

    fn chat(&self) -> Tell {
        Tell::Chat {
            target: Some(self.key.clone()),
            draft: self.draft.clone(),
            place: self.place.clone(),
            first: self.reader.first(),
            rows: self.reader.rows().to_vec(),
            pending: self.pending(),
        }
    }

    fn agent(&self, session: Option<&Session>) -> Agent {
        let old = self.why.is_some() || session.is_some_and(|session| session.why.is_some());
        let row = self.row.as_ref().filter(|_| !self.gone);
        let (state, status) = match row.map(|row| (row.state, row.tool.as_ref())) {
            None if self.coming && old => ("Unknown", "its machine is not reachable".to_owned()),
            None if self.coming => ("Unknown", "not read yet".to_owned()),
            None if self.target.node.is_empty() => ("Unknown", "not there".to_owned()),
            None if self.gone => ("Unknown", "no longer there".to_owned()),
            None => ("Unknown", "not read yet".to_owned()),
            Some((AgentState::Idle, _)) => ("Idle", "idle".to_owned()),
            Some((AgentState::Starting, what)) => {
                let what = what.map_or("its tools", String::as_str);
                ("Starting", format!("begins once {what} is ready or failed"))
            }
            Some((AgentState::Working, Some(tool))) => ("Working", format!("runs {tool}")),
            Some((AgentState::Working, None)) => ("Working", "working".to_owned()),
            Some((AgentState::Asking, _)) => ("Waiting", "waits for you at the machine".to_owned()),
            Some((AgentState::Done, _)) => ("Done", "done".to_owned()),
            Some((AgentState::Stopped, _)) => ("Stopped", "stopped".to_owned()),
            Some((AgentState::Failed, _)) => ("Failed", "failed".to_owned()),
            Some((AgentState::Uncertain, _)) => ("Uncertain", "uncertain how it ended".to_owned()),
        };
        Agent {
            target: self.key.clone(),
            node: session.map_or_else(|| "not there".to_owned(), |it| it.name.clone()),
            name: self.name.clone(),
            status: [
                status.as_str(),
                row.filter(|row| row.kept)
                    .map_or("", |_| ", a message goes with your next one"),
                row.filter(|_| old).map_or("", |_| ", not up to date"),
            ]
            .concat(),
            state,
            busy: self.reader.turn().is_some() || state == "Working",
            turn: self.turn(),
            old,
        }
    }
}

/// One window on the agents of some sessions. After each call, send what
/// [`asks`](Self::asks) gives, and give the page what [`tells`](Self::tells)
/// does.
#[derive(Default)]
pub struct Page {
    sessions: Vec<Session>,
    views: Vec<View>,
    shown: Option<String>,
    /// The words for agents that are not in the list yet.
    words: BTreeMap<String, Words>,
    commands: Vec<Request>,
    /// The messages that were given out and have no answer yet.
    under: Vec<Request>,
    tells: Vec<Tell>,
    world: Option<Tell>,
    companion: Option<Target>,
    picked: Option<(Target, String)>,
}

impl Page {
    /// The machines there are: what each is known by, and what the person calls
    /// it. One that is paired again has to be known by something else.
    ///
    /// Nothing that was read of one that is not among them stays. What the person
    /// wrote to it does, and is not sent.
    pub fn machines(&mut self, machines: Vec<(String, String)>) {
        let has = |it: &Session| machines.iter().any(|(node, _)| *node == it.node);
        let (stay, out): (Vec<_>, Vec<_>) = take(&mut self.sessions).into_iter().partition(has);
        self.sessions = stay;
        for session in out {
            self.take_out(&session.node);
        }
        for (node, name) in machines {
            if let Some(known) = self.sessions.iter_mut().find(|it| it.node == node) {
                known.name = name;
                continue;
            }
            self.sessions.push(Session {
                node,
                session: String::new(),
                name,
                why: None,
                list: true,
                under: None,
                rests: false,
            });
        }
        self.tidy();
    }

    /// Takes the machine `node` out.
    fn take_out(&mut self, node: &str) {
        let unsent = take(&mut self.commands).into_iter();
        let (unsent, rest): (Vec<_>, _) = unsent.partition(|it| it.target.node == node);
        self.commands = rest;
        self.picked = self.picked.take().filter(|(it, _)| it.node != node);
        for view in self.views.iter_mut().filter(|view| view.is_on(node)) {
            view.forget(&mut self.tells);
            for sent in view.sent.iter_mut().filter(|sent| !sent.is_over()) {
                let waits = |request: &Request| unsent.contains(request);
                let (state, why) = match sent.request.take().is_some_and(|it| waits(&it)) {
                    true if !sent.lost => (Sending::Refused, "not sent, as it is not paired now"),
                    _ => (
                        Sending::Unknown,
                        "it may have arrived, and is not paired any more",
                    ),
                };
                (sent.state, sent.why) = (state, Some(why.to_owned()));
                (sent.lost, sent.through) = (false, None);
                let id = sent.id.clone();
                self.tells.push(Tell::Settled { id });
            }
            if self.shown.as_ref() == Some(&view.key) {
                self.tells.push(view.chat());
            }
        }
    }

    /// The machine of the agent `key`, while it has not said which agents it has.
    fn unlisted(&self, key: &str) -> Option<&Session> {
        let mut sessions = self.sessions.iter().filter(|it| it.session.is_empty());
        sessions.find(|it| key.starts_with(&prefix(&it.node)))
    }

    /// Whether the machine of the agent `key` can still say that it has it.
    fn can_come(&self, key: &str) -> bool {
        self.sessions.is_empty() || self.unlisted(key).is_some()
    }

    /// Whether the agent `key` is none that is here, nor one that is about to be.
    fn is_lost(&self, key: &str) -> bool {
        let soon = self.unlisted(key).is_some_and(|it| it.why.is_none());
        let here = self.views.iter().any(|view| view.key == key);
        is_key(key) && !self.sessions.is_empty() && !soon && !here
    }

    /// Takes an agent in of which only the key is known, with the person's words.
    fn take_in(&mut self, key: String) {
        let words = self.words.remove(&key).unwrap_or_default();
        let coming = self.can_come(&key);
        self.views.push(View {
            coming,
            ..View::lost(key, words)
        });
    }

    /// Ends the wait for the agents that do not come.
    fn give_up(&mut self) {
        let coming = self.views.iter().filter(|view| view.coming);
        let keys: Vec<_> = coming.map(|view| view.key.clone()).collect();
        for key in keys {
            if self.can_come(&key) {
                continue;
            }
            let is_shown = self.shown.as_ref() == Some(&key);
            let Some(view) = self.views.iter_mut().find(|view| view.key == key) else {
                continue;
            };
            view.coming = false;
            let mut tells = Vec::new();
            for sent in view.sent.iter_mut().filter(|sent| !sent.is_over()) {
                let (state, why) = match sent.lost {
                    true => (
                        Sending::Unknown,
                        "it may have arrived, and the agent is not there now",
                    ),
                    false => (Sending::Refused, "not sent, as the agent is not there"),
                };
                (sent.state, sent.why) = (state, Some(why.to_owned()));
                (sent.lost, sent.request) = (false, None);
                let id = sent.id.clone();
                tells.push(Tell::Settled { id });
            }
            if is_shown {
                tells.push(view.chat());
            }
            self.tells.extend(tells);
        }
    }

    /// Shows who is not there and has words of the person, and drops the others that
    /// are gone, but for the one in sight and the one the person talks to.
    fn tidy(&mut self) {
        let gone = self.words.keys().filter(|key| self.is_lost(key));
        for key in gone.cloned().collect::<Vec<_>>() {
            self.take_in(key);
        }
        self.give_up();
        let (shown, companion) = (&self.shown, &self.companion);
        self.views.retain(|view| {
            let own = !view.draft.is_empty() || !view.sent.is_empty();
            let picked = companion.as_ref() == Some(&view.target);
            !view.gone || own || picked || shown.as_ref() == Some(&view.key)
        });
    }

    /// What the person wrote that is with no agent, by the key of the agent. It
    /// is to be kept for the next [`remember`](Self::remember).
    pub fn words(&self) -> BTreeMap<String, Words> {
        let mut all = self.words.clone();
        for view in &self.views {
            let over = view.sent.iter().filter(|sent| sent.is_over());
            let words = Words {
                name: view.name.clone(),
                draft: view.draft.clone(),
                kept: over.map(Sent::told).collect(),
            };
            if !words.draft.is_empty() || !words.kept.is_empty() {
                all.insert(view.key.clone(), words);
            }
        }
        all
    }

    /// Takes the words that an earlier page had.
    pub fn remember(&mut self, words: BTreeMap<String, Words>) {
        self.words = words;
    }

    /// Whom the person talks to now.
    pub fn companion(&mut self, target: Option<Target>) {
        self.companion = target;
    }

    /// Whom the person picked to talk to since this was asked, and the name to
    /// show of it.
    pub fn picked(&mut self) -> Option<(Target, String)> {
        self.picked.take()
    }

    /// The key of an agent that is in the list.
    pub fn key(&self, target: &Target) -> Option<&str> {
        let view = self.views.iter().find(|view| view.target == *target)?;
        Some(&view.key)
    }

    /// Asks everything anew, as about once a second.
    pub fn round(&mut self) {
        for session in &mut self.sessions {
            (session.list, session.rests) = (true, false);
        }
        if let Some(view) = self.shown() {
            view.read = true;
        }
    }

    /// The requests to send now. Each needs its [`take`](Self::take).
    pub fn asks(&mut self) -> Vec<Request> {
        let mut asks = Vec::new();
        for request in take(&mut self.commands) {
            let mut under = self.under.iter();
            // One that is sent at the same time could overtake the one before it.
            match request.op {
                Op::Submit { .. } if under.any(|it| it.target == request.target) => {
                    self.commands.push(request);
                }
                Op::Submit { .. } => {
                    self.under.push(request.clone());
                    asks.push(request);
                }
                _ => asks.push(request),
            }
        }
        let shown = self.shown.clone();
        for session in &mut self.sessions {
            if session.under.is_some() || session.rests {
                continue;
            }
            let view = self.views.iter();
            let view = view
                .filter(|view| view.is_in(session) && !view.gone)
                .find(|view| Some(&view.key) == shown.as_ref());
            let asks_for = |view: &View| {
                let op = |op| Request {
                    target: view.target.clone(),
                    op,
                };
                let whole = view.whole.first().map(|whole| {
                    op(Op::Whole {
                        at: whole.at.clone(),
                        row: whole.id.clone(),
                        from: whole.text.len(),
                    })
                });
                let older = view.reader.older().filter(|_| view.older);
                let list = session.list.then(|| list(&session.node));
                let read = view.read.then(|| view.reader.next());
                read.or(list).or(older).or(whole)
            };
            session.under = match view {
                Some(view) => asks_for(view),
                None => session.list.then(|| list(&session.node)),
            };
            asks.extend(session.under.clone());
        }
        asks
    }

    /// What the page is to be told, in this order.
    pub fn tells(&mut self) -> Vec<Tell> {
        let world = self.world();
        if self.world.as_ref() != Some(&world) {
            self.tells.push(world.clone());
            self.world = Some(world);
        }
        take(&mut self.tells)
    }

    /// Everything, for a page that is new.
    pub fn all(&mut self) -> Vec<Tell> {
        self.tells.clear();
        let world = self.world();
        self.world = Some(world.clone());
        let none = Tell::Chat {
            target: None,
            draft: String::new(),
            place: String::new(),
            first: 0,
            rows: Vec::new(),
            pending: Vec::new(),
        };
        let chat = self.shown().map_or(none, |view| view.chat());
        vec![world, chat]
    }

    fn world(&self) -> Tell {
        let nodes = self.sessions.iter().map(|session| {
            let mut views = self.views.iter().filter(|view| view.is_in(session));
            Machine {
                name: session.name.clone(),
                why: (session.why.clone()).or_else(|| views.find_map(|view| view.why.clone())),
            }
        });
        let agents = self.views.iter().filter_map(|view| {
            let mut sessions = self.sessions.iter();
            let session = match view.coming {
                true => self.unlisted(&view.key),
                false => sessions.find(|session| view.is_in(session)),
            };
            // One that is about to be listed comes with its name.
            let soon = view.coming && session.is_none_or(|session| session.why.is_none());
            (!soon || !view.sent.is_empty()).then(|| view.agent(session))
        });
        Tell::World {
            nodes: nodes.collect(),
            agents: agents.collect(),
            companion: self.companion.as_ref().map(key),
        }
    }

    fn view(&mut self, key: &str) -> Option<&mut View> {
        self.views.iter_mut().find(|view| view.key == key)
    }

    fn shown(&mut self) -> Option<&mut View> {
        let key = self.shown.clone()?;
        self.view(&key)
    }

    /// Does what the page asks. `id` is for a command: a new one, or that of a
    /// message which may have been sent before. `false` if the page names what can
    /// be no agent, and then nothing is done. What is for an agent that is not
    /// listed yet waits for it in sight.
    pub fn act(&mut self, action: Action, id: String) -> bool {
        let (Action::Prompt { target, .. }
        | Action::Dismiss { target, .. }
        | Action::Draft { target, .. }
        | Action::Show { target }
        | Action::Stop { target, .. }
        | Action::Place { target, .. }
        | Action::Older { target }
        | Action::Whole { target, .. }
        | Action::Companion { target }) = &action;
        let key = target.clone();
        if is_key(&key) && self.view(&key).is_none() {
            self.take_in(key.clone());
        }
        let is_off = self.unlisted(&key).is_some_and(|it| it.why.is_some());
        let Some(view) = self.view(&key) else {
            return false;
        };
        match action {
            Action::Show { .. } => {
                view.read = true;
                let chat = view.chat();
                self.shown = Some(key);
                self.tells.push(chat);
            }
            Action::Draft { text, .. } => view.draft = text,
            Action::Dismiss { id, .. } => {
                view.sent.retain(|sent| sent.id != id);
                self.tells.push(Tell::Settled { id });
                self.tell_pending(&key);
            }
            Action::Place { at, .. } => {
                if at.len() <= PLACE {
                    view.place = at;
                }
            }
            Action::Older { .. } => view.older = true,
            Action::Companion { .. } if view.gone => {
                let text = "You still talk to the one before, as this agent is not there.";
                self.tells.push(Tell::Notice {
                    level: "error",
                    text: text.to_owned(),
                });
            }
            Action::Companion { .. } => {
                let (target, name) = (view.target.clone(), view.name.clone());
                let mut sessions = self.sessions.iter();
                let machine = sessions.find(|it| it.node == target.node);
                let machine = machine.map_or("", |it| it.name.as_str());
                self.picked = Some((target, format!("{name} on {machine}")));
            }
            Action::Whole { id, .. } => match view.reader.at().cloned() {
                Some(at) if !view.gone => {
                    if !view.whole.iter().any(|it| it.id == id) {
                        let text = String::new();
                        view.whole.push(Whole { id, at, text });
                    }
                }
                _ => self.tells.push(no_whole(key, id)),
            },
            Action::Stop { turn, .. } => {
                let run = view.reader.at().filter(|_| !view.gone);
                let named = turn
                    .rsplit_once(' ')
                    .filter(|(named, _)| run.is_some_and(|at| at.run == *named));
                if let Some(turn) = named.and_then(|(_, turn)| turn.parse().ok()) {
                    let target = view.target.clone();
                    let op = Op::Cancel { id, turn };
                    self.commands.push(Request { target, op });
                } else {
                    self.tells.push(Tell::Notice {
                        level: "error",
                        text: "Not stopped: that turn is over already.".to_owned(),
                    });
                }
            }
            Action::Prompt {
                text, queue, again, ..
            } => {
                if let Some(known) = view.sent.iter().find(|sent| sent.id == id) {
                    if known.is_over() {
                        self.tells.push(Tell::Settled { id });
                    }
                    return true;
                }
                // With the message, or a page that replaces this one would offer
                // it again. Something else that is typed stays.
                if view.draft == text {
                    view.draft.clear();
                }
                let op = Op::Submit {
                    id: id.clone(),
                    text: text.clone(),
                    from: Origin::Person,
                    queue,
                };
                let target = view.target.clone();
                let request = Request { target, op };
                let size = serde_json::to_vec(&request).map_or(usize::MAX, |it| it.len());
                let coming = view.coming;
                let more = match coming {
                    true => TARGET,
                    false => ID.saturating_sub(request.target.node.len()),
                };
                let size = size.saturating_add(more);
                let refused = match (view.gone && !coming, size > MAX_REQUEST) {
                    (true, _) => Some("not sent, as the agent is not there"),
                    (_, true) => Some("not sent, as it is too long"),
                    _ if is_off && !again => Some("not sent, as its machine is not reachable"),
                    _ => None,
                };
                let (state, why) = match (refused, again) {
                    (None, true) if coming => {
                        let why = "it may have arrived before, and its machine has not answered";
                        (Sending::Unknown, Some(why.to_owned()))
                    }
                    (None, _) => (Sending::Sending, None),
                    (Some(why), false) => (Sending::Refused, Some(why.to_owned())),
                    (Some(why), true) => {
                        let why = format!("it may have arrived before, and is now {why}");
                        (Sending::Unknown, Some(why))
                    }
                };
                view.sent.push(Sent {
                    id: id.clone(),
                    request: refused.is_none().then(|| request.clone()),
                    text,
                    state,
                    why,
                    lost: refused.is_none() && again,
                    through: None,
                });
                match refused {
                    Some(_) => self.tells.push(Tell::Settled { id }),
                    None if coming => {}
                    None => self.commands.push(request),
                }
                self.tell_pending(&key);
            }
        }
        true
    }

    fn tell_pending(&mut self, key: &str) {
        if self.shown.as_deref() == Some(key)
            && let Some(view) = self.view(key)
        {
            let told = view.tell_pending();
            self.tells.push(told);
        }
    }

    /// Takes what came of `asked`, which [`asks`](Self::asks) gave.
    pub fn take(&mut self, asked: &Request, reply: Result<Reply, Lost>) {
        if !asked.op.reads() {
            return self.commanded(asked, reply);
        }
        let mut sessions = self.sessions.iter_mut();
        let Some(session) = sessions.find(|it| it.under.as_ref() == Some(asked)) else {
            return;
        };
        session.under = None;
        session.rests = matches!(
            reply,
            Err(_) | Ok(Reply::Rejected(Reject::Busy | Reject::Stale))
        );
        if matches!(reply, Ok(Reply::Rejected(Reject::Busy))) {
            return;
        }
        // A lost link belongs to the machine, even if the person switches agents.
        if reply.is_err() {
            session.why = Some("not reachable, reconnecting".to_owned());
        }
        if asked.op == Op::List {
            session.list = false;
            let node = session.node.clone();
            return self.listed(&node, reply);
        }
        let mut views = self.views.iter_mut();
        let Some(view) = views.find(|view| view.target == asked.target) else {
            return;
        };
        let shown = self.shown.as_ref() == Some(&view.key);
        let told = match &asked.op {
            Op::Read { .. } => read(view, asked, reply),
            Op::Older { .. } => older(view, asked, reply),
            _ => whole(view, asked, reply),
        };
        // Those name their agent, and somebody waits for them there.
        let named = |tell: &Tell| matches!(tell, Tell::Older { .. } | Tell::Whole { .. });
        self.tells
            .extend(told.into_iter().filter(|tell| shown || named(tell)));
    }

    /// Takes the list of the agents of the machine `node`.
    fn listed(&mut self, node: &str, reply: Result<Reply, Lost>) {
        let mut sessions = self.sessions.iter_mut();
        let Some(here) = sessions.find(|it| it.node == node) else {
            return;
        };
        let (rows, problem) = match reply {
            Ok(Reply::Agents { session, agents }) => {
                here.session = session;
                (Some(agents), None)
            }
            Ok(Reply::Rejected(Reject::Denied)) => (Some(Vec::new()), Some("not allowed")),
            Ok(Reply::Rejected(reject)) => (None, Some(why(&reject))),
            Ok(_) => (None, Some("not understood")),
            Err(_) => return,
        };
        here.why = problem.map(str::to_owned);
        let session = here.session.clone();
        let Some(mut rows) = rows else { return };
        for view in self.views.iter_mut().filter(|view| view.is_on(node)) {
            // Those of a session that was there before are gone too.
            let same = view.target.session == session;
            let mut agents = rows.iter();
            let at = agents.position(|row| same && row.agent == view.target.agent);
            if let Some(row) = at.map(|at| rows.remove(at)) {
                view.read |= view.gone;
                (view.name, view.gone) = (row.title.clone(), false);
                view.row = Some(row);
            } else if !view.gone {
                view.forget(&mut self.tells);
                if self.shown.as_ref() == Some(&view.key) {
                    self.tells.push(view.chat());
                }
            }
        }
        for row in rows {
            let target = Target {
                node: node.to_owned(),
                session: session.clone(),
                agent: row.agent.clone(),
            };
            let key = key(&target);
            // Words for it can have been here first.
            let at = self.views.iter().position(|view| view.key == key);
            let (mut place, mut came) = (String::new(), false);
            let mut words = match at.map(|at| self.views.remove(at)) {
                Some(view) => {
                    (place, came) = (view.place, view.coming);
                    (view.draft, view.sent)
                }
                None => {
                    let words = self.words.remove(&key).unwrap_or_default();
                    let kept = words.kept.into_iter().map(Sent::kept);
                    (words.draft, kept.collect())
                }
            };
            // What waited for it goes now, and what may have arrived once all are here.
            for sent in &mut words.1 {
                let waits = !sent.lost && !sent.is_over();
                if let Some(request) = &mut sent.request {
                    request.target = target.clone();
                    self.commands.extend(waits.then(|| request.clone()));
                }
            }
            let is_shown = self.shown.as_ref() == Some(&key);
            self.views.push(View {
                row: Some(row.clone()),
                // One in sight is read at once.
                read: is_shown,
                place,
                draft: words.0,
                sent: words.1,
                ..View::new(key, target, row.title)
            });
            if let Some(view) = self.views.last().filter(|_| is_shown && came) {
                self.tells.push(view.chat());
            }
        }
        self.tidy();
        // The session can be reached, so what may be lost is told again.
        let mut again = Vec::new();
        for view in self.views.iter_mut().filter(|view| view.is_on(node)) {
            for sent in view.sent.iter_mut().filter(|_| !view.gone) {
                if sent.lost && sent.state == Sending::Unknown {
                    (sent.state, sent.why) = (Sending::Sending, None);
                    self.commands.extend(sent.request.clone());
                    again.push(view.key.clone());
                }
            }
        }
        for key in again {
            self.tell_pending(&key);
        }
    }

    /// Takes what came of a command.
    fn commanded(&mut self, asked: &Request, reply: Result<Reply, Lost>) {
        if let Some(at) = self.under.iter().position(|it| it == asked) {
            self.under.remove(at);
        }
        if let Op::Cancel { .. } = asked.op {
            let text = match reply {
                Ok(Reply::Accepted { .. }) => None,
                Ok(Reply::Rejected(Reject::Uncertain)) | Err(Lost::Unknown) => {
                    Some("It is uncertain whether it stopped.".to_owned())
                }
                Ok(Reply::Rejected(Reject::Stale)) => {
                    Some("Not stopped: that turn is over already.".to_owned())
                }
                Ok(Reply::Rejected(reject)) => Some(format!("Not stopped: {}.", why(&reject))),
                Ok(_) => Some("It is uncertain whether it stopped.".to_owned()),
                Err(Lost::Unsent) => Some("Not stopped: not reachable.".to_owned()),
            };
            let level = "error";
            self.tells
                .extend(text.map(|text| Tell::Notice { level, text }));
            if let Some(view) = self.shown() {
                view.read = true;
            }
            return;
        }
        let mut views = self.views.iter_mut();
        let Some(view) = views.find(|view| view.target == asked.target) else {
            return;
        };
        let mut all = view.sent.iter_mut();
        let Some(sent) = all.find(|sent| sent.request.as_ref() == Some(asked)) else {
            return;
        };
        let (state, problem) = match reply {
            Ok(Reply::Accepted { through }) => {
                (sent.through, sent.lost) = (Some(through), false);
                view.read = true;
                (Sending::Sending, None)
            }
            Ok(Reply::Rejected(Reject::Uncertain)) => {
                sent.lost = false;
                (Sending::Unknown, Some(why(&Reject::Uncertain)))
            }
            // An earlier try may have arrived. A refusal is of this one only.
            Ok(Reply::Rejected(Reject::Busy)) | Err(_) if sent.lost => {
                (Sending::Unknown, Some("the link was lost"))
            }
            Ok(_) if sent.lost => {
                sent.lost = false;
                (
                    Sending::Unknown,
                    Some("the link was lost, and now it is refused"),
                )
            }
            Ok(Reply::Rejected(reject)) => (Sending::Refused, Some(why(&reject))),
            Err(Lost::Unsent) => (Sending::Refused, Some("not sent")),
            Err(Lost::Unknown) | Ok(_) => {
                sent.lost = true;
                (Sending::Unknown, Some("the link was lost"))
            }
        };
        let settled = !sent.lost;
        (sent.state, sent.why) = (state, problem.map(str::to_owned));
        view.settle();
        let key = view.key.clone();
        self.tell_pending(&key);
        if let Op::Submit { id, .. } = &asked.op
            && settled
        {
            self.tells.push(Tell::Settled { id: id.clone() });
        }
    }
}

/// Takes what is new in a conversation.
fn read(view: &mut View, asked: &Request, reply: Result<Reply, Lost>) -> Vec<Tell> {
    view.read = false;
    view.why = match &reply {
        Ok(Reply::Rejected(reject)) => Some(why(reject).to_owned()),
        Err(_) => return Vec::new(),
        Ok(_) => None,
    };
    let (Ok(reply), None) = (reply, &view.why) else {
        return Vec::new();
    };
    let told = match view.reader.take(asked, reply) {
        // It does not fit what is here, so all is read again.
        None => {
            view.reader = Reader::new(view.target.clone());
            return Vec::new();
        }
        Some(Change::Nothing) => None,
        Some(Change::From(at)) => Some(Tell::Rows {
            target: view.key.clone(),
            at,
            rows: view.reader.rows().get(at..).unwrap_or_default().to_vec(),
        }),
        Some(Change::All | Change::Above(_)) => Some(view.chat()),
    };
    let waited = view.sent.len();
    view.settle();
    let pending = (view.sent.len() != waited).then(|| view.tell_pending());
    told.into_iter().chain(pending).collect()
}

/// Takes rows that go above the others.
fn older(view: &mut View, asked: &Request, reply: Result<Reply, Lost>) -> Vec<Tell> {
    let reply = match reply {
        // Once it is up to date it asks again.
        Ok(Reply::Rejected(Reject::Stale)) => {
            view.read = true;
            return Vec::new();
        }
        Err(_) => return Vec::new(),
        Ok(reply) => reply,
    };
    view.older = false;
    vec![match view.reader.take(asked, reply) {
        Some(Change::Above(above)) => Tell::Older {
            target: view.key.clone(),
            first: view.reader.first(),
            rows: view.reader.rows().get(..above).unwrap_or_default().to_vec(),
        },
        _ => view.chat(),
    }]
}

/// Takes a part of a row.
fn whole(view: &mut View, asked: &Request, reply: Result<Reply, Lost>) -> Vec<Tell> {
    let Op::Whole { at, row, from } = &asked.op else {
        return Vec::new();
    };
    // It may be there no more, or wanted anew.
    let fits = |it: &Whole| it.id == *row && it.at == *at && it.text.len() == *from;
    let Some(found) = view.whole.iter().position(fits) else {
        return Vec::new();
    };
    let mut part = view.whole.remove(found);
    let row = match reply {
        Ok(Reply::Part { text, more }) => {
            part.text.push_str(&text);
            if more && !text.is_empty() && part.text.len() <= LONGEST {
                view.whole.insert(0, part);
                return Vec::new();
            }
            let row: Option<Row> = serde_json::from_str(&part.text).ok();
            row.filter(|_| !more).ok_or("It is too long to show here.")
        }
        Ok(Reply::Rejected(Reject::Stale | Reject::Missing)) => Err("It has changed meanwhile."),
        Ok(_) => Err("It cannot be read."),
        Err(_) => Err("The machine is not reachable."),
    };
    let (row, why) = match row {
        Ok(row) => (Some(row), None),
        Err(why) => (None, Some(why.to_owned())),
    };
    vec![Tell::Whole {
        target: view.key.clone(),
        id: part.id,
        row,
        why,
    }]
}
