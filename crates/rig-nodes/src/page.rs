//! What stands between the links and a page that shows agents. It tells the
//! page what to show, takes what the page asks for, and keeps all that must
//! outlive the page: cursors, drafts, and the messages on their way. It has no
//! clock and no network, so a shell in any engine runs it. What the person wrote is
//! in its [`Desk`], and nowhere else.
//!
//! ```
//! use rig_nodes::{Action, Page};
//!
//! let mut page = Page::default();
//! page.machines(vec![("its id".to_owned(), "laptop".to_owned())]);
//! page.round();
//! assert_eq!(page.asks().len(), 1, "for the agents of the session");
//! ```

use std::collections::{BTreeMap, BTreeSet};
use std::mem::take;

pub use desk::Desk;
use desk::{End, Out};

use serde::{Deserialize, Serialize};

use crate::{
    About, AgentRow, AgentState, Change, Cursor, FoxRow, MAX_REQUEST, Op, Origin, Reader, Reject,
    Reply, Request, Row, SessionRow, Target,
};

mod desk;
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

/// An unfinished reply to one live question, separate from the message line.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AnswerDraft {
    pub question: String,
    pub text: String,
    pub choices: Vec<String>,
}

/// What ending a session would discard for one listed agent.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Unsent {
    pub key: String,
    pub name: String,
    pub draft: String,
    pub answer: Option<AnswerDraft>,
    pub files: usize,
}

/// What a page can ask. `target` is a key that it was told. `Companion` has the
/// fox and the voice talk to that agent.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(tag = "t", rename_all = "snake_case", deny_unknown_fields)]
pub enum Action {
    /// With `queue` a busy agent gets it after its turn. `age` is how long ago Enter
    /// was pressed, in milliseconds.
    Prompt {
        target: String,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        attached: Vec<String>,
        text: String,
        #[serde(default)]
        queue: bool,
        #[serde(default)]
        age: u64,
    },
    /// The person wants the message `id` to go now, which is late or may have
    /// arrived. It is done once all the same.
    Again {
        target: String,
        id: String,
        #[serde(default)]
        age: u64,
    },
    /// The person needs the message `id` no more.
    Dismiss {
        target: String,
        id: String,
    },
    /// `at` is where the caret is in it, as a browser counts.
    Draft {
        target: String,
        text: String,
        #[serde(default)]
        at: Option<usize>,
    },
    Files {
        target: String,
        count: usize,
    },
    AnswerDraft {
        target: String,
        answer: Option<AnswerDraft>,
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
        #[serde(skip_serializing_if = "Option::is_none")]
        ended: Option<serde_json::Value>,
        #[serde(skip_serializing_if = "Option::is_none")]
        next: Option<serde_json::Value>,
    },
    /// The page is to show this agent, as the one it shows is gone.
    Turn {
        target: String,
    },
    /// All that was typed and not sent, by agent, for a page that is new.
    Drafts {
        drafts: BTreeMap<String, String>,
        /// Where the caret was in those where it was not at the end.
        carets: BTreeMap<String, usize>,
        #[serde(skip_serializing_if = "BTreeMap::is_empty")]
        answers: BTreeMap<String, AnswerDraft>,
    },
    /// The conversation to show. `first` rows are above `rows`.
    Chat {
        target: Option<String>,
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
    /// Its session: a name for the program, and what the person calls it. Empty of an
    /// agent that is in no list.
    pub group: String,
    /// The session's advertised command bits, omitted when unknown.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub commands: Option<u64>,
    /// The same fox as on the desktop, when the session reports one.
    pub fox: Option<FoxRow>,
    pub session: String,
    pub name: String,
    pub status: String,
    pub state: &'static str,
    pub busy: bool,
    /// The turn that runs, to stop it. Of an agent that is not read it is not known.
    pub turn: Option<String>,
    /// Whether this may have changed since.
    pub old: bool,
    /// The agent it is a helper of, if it is one. That one is in the list too.
    pub of: Option<String>,
    /// What the person calls it by: the next one after the highest there is, and its own
    /// until it ends. 0 of a helper, and of one that is in no list.
    pub number: usize,
    /// Whether it ended a turn that the person has not looked at.
    pub unseen: bool,
    pub about: Option<About>,
}

/// A message that is not among the rows yet.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Message {
    pub id: String,
    pub text: String,
    pub state: Sending,
    pub why: Option<String>,
    /// Whether the person can have it sent now.
    pub sends: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Sending {
    /// For the one before it, or for its machine.
    Waits,
    Sending,
    /// It may have arrived. The next one waits.
    Unknown,
    /// It did not leave in time, and goes only if the person wants it.
    Asks,
    /// It did not happen.
    Refused,
    /// The agent has it, and the rows do not yet.
    Arrived,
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
    let op = Op::ListAbout;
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

/// One outstanding read per machine, across all its sessions.
struct Session {
    node: String,
    listed: bool,
    name: String,
    why: Option<String>,
    /// Whether its agents are to be read.
    list: bool,
    /// The question it has not answered.
    under: Option<Request>,
    /// It was busy or out of reach, so it is not asked before the next round.
    rests: bool,
}

/// A row that is fetched whole.
struct Whole {
    id: String,
    at: Cursor,
    text: String,
}

/// An agent that is in the list of its machine.
struct View {
    key: String,
    target: Target,
    row: AgentRow,
    commands: Option<u64>,
    stale: Option<String>,
    fox: Option<FoxRow>,
    /// What the person calls its session, and which run of it that is.
    session: String,
    incarnation: String,
    /// The key of the agent it is a helper of.
    of: Option<String>,
    number: usize,
    unseen: bool,
    /// A message did not get through, so none is tried before the next round.
    rests: bool,
    reader: Reader,
    /// What to ask for: what is new, older rows, and all of some, one by one.
    read: bool,
    older: bool,
    whole: Vec<Whole>,
    why: Option<String>,
}

impl View {
    fn new(key: String, target: Target, row: AgentRow) -> Self {
        Self {
            key,
            reader: Reader::new(target.clone()),
            target,
            row,
            commands: None,
            stale: None,
            fox: None,
            session: String::new(),
            incarnation: String::new(),
            of: None,
            number: 0,
            unseen: false,
            rests: false,
            read: false,
            older: false,
            whole: Vec::new(),
            why: None,
        }
    }

    fn is_on(&self, node: &str) -> bool {
        self.target.node == node
    }

    fn is_in(&self, session: &Session) -> bool {
        self.is_on(&session.node)
    }

    /// The turn that runs, by a name that no other has, also after a restart.
    fn turn(&self) -> Option<String> {
        let (at, turn) = (self.reader.at()?, self.reader.turn()?);
        Some(format!("{} {turn}", at.run))
    }

    fn agent(&self, session: Option<&Session>) -> Agent {
        let stale = self.stale.as_ref().or_else(|| session?.why.as_ref());
        let old = self.why.is_some() || stale.is_some();
        let (state, status) = match (self.row.state, self.row.tool.as_ref()) {
            (AgentState::Idle, _) => ("Idle", "idle".to_owned()),
            (AgentState::Starting, what) => {
                let what = what.map_or("its tools", String::as_str);
                ("Starting", format!("begins once {what} is ready or failed"))
            }
            (AgentState::Working, Some(tool)) => ("Working", format!("runs {tool}")),
            (AgentState::Working, None) => ("Working", "working".to_owned()),
            (AgentState::Asking, _) => ("Waiting", "asks you".to_owned()),
            (AgentState::Done, _) => ("Done", "done".to_owned()),
            (AgentState::Stopped, _) => ("Stopped", "stopped".to_owned()),
            (AgentState::Failed, _) => ("Failed", "failed".to_owned()),
            (AgentState::Uncertain, _) => ("Uncertain", "uncertain how it ended".to_owned()),
        };
        Agent {
            target: self.key.clone(),
            node: session.map_or_else(|| "not there".to_owned(), |it| it.name.clone()),
            group: format!("{:016x}", hash(&[&self.target.node, &self.target.session])),
            session: self.session.clone(),
            commands: self.commands,
            fox: self.fox.clone(),
            name: self.row.title.clone(),
            status: stale.cloned().unwrap_or_else(|| {
                [
                    status.as_str(),
                    match self.row.kept {
                        true => ", a message goes with your next one",
                        false => "",
                    },
                    if old { ", not up to date" } else { "" },
                ]
                .concat()
            }),
            state: if stale.is_some() { "Unknown" } else { state },
            busy: stale.is_some() || self.reader.turn().is_some() || state == "Working",
            turn: self.turn(),
            old,
            of: self.of.clone(),
            number: self.number,
            unseen: self.unseen,
            about: self.row.about.clone(),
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
    /// The names of all agents that were listed, for when one is gone.
    names: BTreeMap<String, String>,
    desk: Desk,
    /// The time, in milliseconds since 1970.
    now: u64,
    /// The stops that were not sent yet.
    commands: Vec<Request>,
    /// The messages that have no answer yet, and whether each was tried before.
    under: Vec<(Request, bool)>,
    tells: Vec<Tell>,
    /// What the page was told last of the messages in sight.
    waits: Vec<Message>,
    world: Option<Tell>,
    companion: Option<Target>,
    ended: Option<String>,
    next: Option<(Target, String)>,
    picked: Option<(Target, String)>,
    /// The agent to go to instead of one that is gone since before this run. Once.
    turn: Option<Option<String>>,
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
                listed: false,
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
        self.commands.retain(|it| it.target.node != node);
        self.picked = self.picked.take().filter(|(it, _)| it.node != node);
        self.keep(|view| !view.is_on(node));
    }

    /// Drops all that was read of the agents that are not `here`.
    fn keep(&mut self, here: impl Fn(&View) -> bool) {
        let (stay, out): (Vec<_>, Vec<_>) = take(&mut self.views).into_iter().partition(here);
        self.views = stay;
        for View { key, whole, .. } in out {
            if self.desk.shown.as_ref() == Some(&key) {
                let chat = self.chat();
                self.tells.push(chat);
            }
            let whole = whole.into_iter();
            self.tells
                .extend(whole.map(|it| no_whole(key.clone(), it.id)));
        }
    }

    /// The machine of the agent `key`, while it has not said which agents it has.
    fn unlisted(&self, key: &str) -> Option<&Session> {
        let mut sessions = self.sessions.iter().filter(|it| !it.listed);
        sessions.find(|it| key.starts_with(&prefix(&it.node)))
    }

    /// Whether the agent `key` is not there, and its machine cannot say that it is.
    fn is_lost(&self, key: &str) -> bool {
        let here = self.views.iter().any(|view| view.key == key);
        !self.sessions.is_empty() && self.unlisted(key).is_none() && !here
    }

    /// Why the agent `key` cannot be reached now.
    fn far(&self, key: &str) -> Option<&'static str> {
        let mut views = self.views.iter();
        let node = views.find(|view| view.key == key);
        let mut sessions = self.sessions.iter();
        let session = match node {
            Some(view) => sessions.find(|session| view.is_in(session)),
            None => return Some("for its machine, which has not answered yet"),
        };
        let is_off = session.is_none_or(|session| session.why.is_some());
        is_off.then_some("for its machine, which is not reachable")
    }

    /// The messages to the agent in sight that are not among its rows.
    fn pending(&self) -> Vec<Message> {
        let key = self.desk.shown.as_deref().unwrap_or_default();
        let Some(letters) = self.desk.all.get(key) else {
            return Vec::new();
        };
        let under = self
            .under
            .iter()
            .find_map(|(asked, before)| match &asked.op {
                Op::Submit { id, .. } if self::key(&asked.target) == key => {
                    Some((id.as_str(), *before))
                }
                _ => None,
            });
        letters.told(self.now, under, self.far(key), self.is_lost(key))
    }

    /// The conversation in sight.
    fn chat(&self) -> Tell {
        let shown = self.desk.shown.clone();
        let mut views = self.views.iter();
        let view = views.find(|view| Some(&view.key) == shown.as_ref());
        let letters = shown.as_ref().and_then(|key| self.desk.all.get(key));
        Tell::Chat {
            place: letters.map(|it| it.place.clone()).unwrap_or_default(),
            first: view.map_or(0, |view| view.reader.first()),
            rows: view.map_or_else(Vec::new, |view| view.reader.rows().to_vec()),
            pending: self.pending(),
            target: shown,
        }
    }

    /// Ends the wait of what is for agents that are not there, and has one in sight.
    /// Whether the agent `key` is gone, and nothing of the person waits there.
    fn is_over(&self, key: &str) -> bool {
        let words = self.desk.all.get(key).is_some_and(|it| it.has_words());
        self.is_lost(key) && !words
    }

    fn tidy(&mut self) {
        let keys = self.desk.all.keys();
        let lost: Vec<_> = keys.filter(|key| self.is_lost(key)).cloned().collect();
        for key in lost {
            if let Some(letters) = self.desk.all.get_mut(&key) {
                letters.lose();
                if !letters.has_words() {
                    self.desk.all.remove(&key);
                }
            }
        }
        // The list came after the page: one that no list of this run had is from before.
        let before = self
            .desk
            .shown
            .as_ref()
            .filter(|key| !self.names.contains_key(*key));
        if self.turn.is_none()
            && before.is_some_and(|key| self.is_over(key))
            && let Some(next) = self.views.first()
        {
            self.turn = Some(Some(next.key.clone()));
        }
        if self.desk.shown.is_none() {
            let is_companion = |view: &&View| self.companion.as_ref() == Some(&view.target);
            let next = self.views.iter().find(is_companion);
            let next = next.or_else(|| self.views.first());
            if let Some(key) = next.map(|view| view.key.clone()) {
                self.show(key);
            }
        }
    }

    fn show(&mut self, key: String) {
        for view in self.views.iter_mut().filter(|view| view.key == key) {
            (view.read, view.unseen) = (true, false);
        }
        self.desk.shown = Some(key);
        let chat = self.chat();
        self.tells.push(chat);
    }

    /// A page for what is on `desk`.
    pub fn with(desk: Desk) -> Self {
        Self {
            desk,
            ..Self::default()
        }
    }

    /// What is to be on disk before the page is told that something was taken, and
    /// before a message of [`asks`](Self::asks) leaves.
    pub fn desk(&self) -> &Desk {
        &self.desk
    }

    /// It is `now`, in milliseconds since 1970.
    pub fn at(&mut self, now: u64) {
        self.now = now;
    }

    /// Whether there is a message to send or to hear of, also while nobody looks.
    pub fn is_busy(&self) -> bool {
        !self.under.is_empty() || self.desk.waits(self.now)
    }

    /// The agent actually in sight, if still reachable.
    pub fn in_sight(&self) -> Option<(Target, String)> {
        let key = self.desk.shown.as_deref()?;
        let view = self.views.iter().find(|view| view.key == key)?;
        (self.stale(key).is_none() && view.why.is_none())
            .then(|| (view.target.clone(), view.row.title.clone()))
    }

    /// The confirmed end of the selected session and an optional replacement to offer.
    pub fn ended(&mut self, name: Option<String>, next: Option<(Target, String)>) {
        self.ended = name;
        self.next = next;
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

    /// The key that the agent `target` has, or will have once it is listed.
    pub fn key_of(target: &Target) -> String {
        key(target)
    }

    /// The agent and run that are both listed and in sight.
    pub fn visible(&self, key: &str) -> Option<(Target, String)> {
        if self.desk.shown.as_deref()? != key {
            return None;
        }
        self.listing(key)
    }

    /// The agent with this key, and the run of its session, if it is in the list.
    pub fn listing(&self, key: &str) -> Option<(Target, String)> {
        let view = self.views.iter().find(|view| view.key == key)?;
        Some((view.target.clone(), view.incarnation.clone()))
    }

    /// Why this view shows the last known roster instead of a fresh one.
    pub fn stale(&self, key: &str) -> Option<&str> {
        let view = self.views.iter().find(|view| view.key == key)?;
        view.stale
            .as_deref()
            .or_else(|| self.sessions.iter().find(|s| view.is_in(s))?.why.as_deref())
    }

    /// Unsent work for this agent or its session. Gone agents can still have letters but no view.
    pub fn unsent(&self, key: &str, session: bool) -> Vec<Unsent> {
        let Some((target, _)) = self.listing(key) else {
            return Vec::new();
        };
        self.views
            .iter()
            .filter(|view| {
                view.key == key
                    || session
                        && view.target.node == target.node
                        && view.target.session == target.session
            })
            .filter_map(|view| {
                let it = self.desk.all.get(&view.key)?;
                (it.answer.is_some() || !it.draft.trim().is_empty() || it.files > 0).then(|| {
                    Unsent {
                        key: view.key.clone(),
                        name: view.row.title.clone(),
                        draft: it.draft.clone(),
                        answer: it.answer.clone(),
                        files: it.files,
                    }
                })
            })
            .collect()
    }

    /// Removes only the drafts that were kept before a successful stop.
    pub fn forget(&mut self, drafts: &[Unsent]) {
        for draft in drafts {
            let Some(it) = self.desk.all.get_mut(&draft.key) else {
                continue;
            };
            if it.draft == draft.draft {
                it.draft.clear();
                it.caret = None;
            }
            if it.answer == draft.answer {
                it.answer = None;
            }
            it.files = 0;
        }
        self.tidy();
    }

    /// Puts `texts`, which the agent with this key no longer has, before what is
    /// typed for it. Done twice it is there once.
    pub fn takes_back(&mut self, key: &str, texts: &[&str]) {
        let letters = self.desk.all.entry(key.to_owned()).or_default();
        let words = texts.join("\n\n");
        if words.trim().is_empty() || letters.draft.starts_with(&words) {
            return;
        }
        letters.caret = None;
        letters.draft = match letters.draft.trim() {
            "" => words,
            _ => format!("{words}\n\n{}", letters.draft),
        };
        if let Some(view) = self.views.iter().find(|view| view.key == key) {
            letters.name = view.row.title.clone();
        }
    }

    /// Asks everything anew, as about once a second.
    pub fn round(&mut self) {
        for session in &mut self.sessions {
            (session.list, session.rests) = (true, false);
        }
        for view in &mut self.views {
            view.read |= self.desk.shown.as_ref() == Some(&view.key);
            view.rests = false;
        }
    }

    /// The requests to send now. Each needs its [`take`](Self::take).
    pub fn asks(&mut self) -> Vec<Request> {
        let mut asks = take(&mut self.commands);
        asks.extend(self.letters());
        let shown = self.desk.shown.clone();
        for session in &mut self.sessions {
            if session.under.is_some() || session.rests {
                continue;
            }
            let view = self.views.iter();
            let view = view
                .filter(|view| view.is_in(session))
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

    /// The messages to send now: of each agent the oldest that did not end.
    fn letters(&mut self) -> Vec<Request> {
        let mut asks = Vec::new();
        for view in self.views.iter().filter(|view| !view.rests) {
            let mut sessions = self.sessions.iter();
            let is_off = sessions.any(|it| view.is_in(it) && it.why.is_some());
            let mut under = self.under.iter();
            let is_under = under.any(|(asked, _)| asked.target == view.target);
            let Some(out) = self.desk.head(&view.key) else {
                continue;
            };
            if is_off || is_under || out.is_late(self.now) {
                continue;
            }
            let request = Request {
                target: view.target.clone(),
                op: Op::Submit {
                    attached: out.attached.clone(),
                    continues: None,
                    id: out.id.clone(),
                    text: out.text.clone(),
                    from: Origin::Person,
                    queue: out.queue,
                },
            };
            self.under.push((request.clone(), out.tried));
            (out.tried, out.why) = (true, None);
            asks.push(request);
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
        // After the list, as the page finds the agent there.
        if let Some(target) = self.turn.as_mut().and_then(Option::take) {
            self.tells.push(Tell::Turn { target });
        }
        let told = self.tells.iter().rev().find_map(|tell| match tell {
            Tell::Chat { pending, .. } => Some(pending),
            _ => None,
        });
        // It can change with the time alone.
        let pending = self.pending();
        if *told.unwrap_or(&self.waits) != pending
            && let Some(target) = self.desk.shown.clone()
        {
            let pending = pending.clone();
            self.tells.push(Tell::Pending { target, pending });
        }
        self.waits = pending;
        take(&mut self.tells)
    }

    /// Everything, for a page that is new.
    pub fn all(&mut self) -> Vec<Tell> {
        // One that is gone is not what somebody opens a window for.
        if let Some(key) = self.desk.shown.clone()
            && self.is_over(&key)
            && !self.views.is_empty()
        {
            self.desk.shown = None;
            self.tidy();
        }
        self.tells.clear();
        let world = self.world();
        self.world = Some(world.clone());
        self.waits = self.pending();
        let all = self.desk.all.iter();
        let answers = all
            .clone()
            .filter_map(|(key, it)| Some((key.clone(), it.answer.clone()?)))
            .collect();
        let drafts = all.filter(|(_, letters)| !letters.draft.is_empty());
        let carets = drafts
            .clone()
            .filter_map(|(key, it)| Some((key.clone(), it.caret?)));
        let carets = carets.collect();
        let drafts = drafts.map(|(key, letters)| (key.clone(), letters.draft.clone()));
        let drafts = Tell::Drafts {
            drafts: drafts.collect(),
            carets,
            answers,
        };
        vec![world, drafts, self.chat()]
    }

    fn world(&self) -> Tell {
        let nodes = self.sessions.iter().map(|session| {
            let mut views = self.views.iter().filter(|view| view.is_in(session));
            Machine {
                name: session.name.clone(),
                why: (session.why.clone()).or_else(|| views.find_map(|view| view.why.clone())),
            }
        });
        let agents = self.views.iter().map(|view| {
            let session = self.sessions.iter().find(|session| view.is_in(session));
            view.agent(session)
        });
        let agents = agents.chain(self.absent()).collect();
        Tell::World {
            nodes: nodes.collect(),
            agents,
            companion: self.companion.as_ref().map(key),
            ended: self
                .ended
                .as_ref()
                .map(|name| serde_json::json!({"name":name})),
            next: self
                .next
                .as_ref()
                .map(|(t, name)| serde_json::json!({"name":name,"target":key(t)})),
        }
    }

    /// The agents that are not in any list and have words of the person, are in sight,
    /// or are the one the person talks to.
    fn absent(&self) -> Vec<Agent> {
        let with_words = self.desk.all.iter().filter(|(_, it)| it.has_words());
        let mut keys: BTreeSet<_> = with_words.map(|(key, _)| key.clone()).collect();
        keys.extend(self.desk.shown.clone());
        let companion = self.companion.as_ref().map(key);
        keys.extend(
            companion
                .iter()
                .filter(|key| self.names.contains_key(*key))
                .cloned(),
        );
        keys.retain(|key| self.views.iter().all(|view| view.key != *key));
        let agents = keys.into_iter().filter_map(|key| {
            let letters = self.desk.all.get(&key);
            let mut sessions = self.sessions.iter();
            let session = sessions.find(|it| key.starts_with(&prefix(&it.node)));
            let status = match session.filter(|it| !it.listed) {
                // One that is about to be listed comes with its name.
                Some(session) if session.why.is_none() => {
                    letters.filter(|it| !it.out.is_empty())?;
                    "not read yet"
                }
                Some(_) => "its machine is not reachable",
                None if self.sessions.is_empty() => return None,
                None if companion.as_ref() == Some(&key)
                    && self.ended.is_none()
                    && !self.companion.as_ref().is_some_and(|target| {
                        self.views.iter().any(|it| {
                            it.target.node == target.node && it.target.session == target.session
                        })
                    }) =>
                {
                    "cannot be reached now"
                }
                None => "no longer there",
            };
            let name = letters.map(|it| &it.name).filter(|name| !name.is_empty());
            let name = self
                .names
                .get(&key)
                .or(name)
                .map_or("an agent", String::as_str);
            Some(Agent {
                node: session.map_or("not there", |it| &it.name).to_owned(),
                group: String::new(),
                commands: None,
                fox: None,
                session: String::new(),
                name: name.to_owned(),
                status: status.to_owned(),
                state: "Unknown",
                busy: false,
                turn: None,
                old: false,
                of: None,
                number: 0,
                unseen: false,
                about: None,
                target: key,
            })
        });
        agents.collect()
    }

    /// Does what the person did in the page `stream`, where it was the `number`th
    /// thing. Once: if it was taken before, nothing is done. None is what nobody
    /// understands. `false` if it is that, or names no agent.
    pub fn did(&mut self, stream: &str, number: u64, action: Option<Action>) -> bool {
        if !self.desk.takes(stream, number) {
            return true;
        }
        let id = format!("{stream}-{number}");
        action.is_some_and(|action| self.act(action, id))
    }

    fn say(&mut self, text: &str) {
        self.tells.push(Tell::Notice {
            level: "error",
            text: text.to_owned(),
        });
    }

    /// Does what the page asks. `id` is for a command that is new. `false` if the page
    /// names what can be no agent, and then nothing is done.
    pub fn act(&mut self, action: Action, id: String) -> bool {
        let (Action::Prompt { target, .. }
        | Action::Again { target, .. }
        | Action::Dismiss { target, .. }
        | Action::Draft { target, .. }
        | Action::Files { target, .. }
        | Action::AnswerDraft { target, .. }
        | Action::Show { target }
        | Action::Stop { target, .. }
        | Action::Place { target, .. }
        | Action::Older { target }
        | Action::Whole { target, .. }
        | Action::Companion { target }) = &action;
        let key = target.clone();
        if !is_key(&key) {
            return false;
        }
        let lost = self.is_lost(&key);
        let mut views = self.views.iter_mut();
        let mut view = views.find(|view| view.key == key);
        let mut under = self
            .under
            .iter()
            .filter_map(|(asked, before)| match &asked.op {
                Op::Submit { id, .. } => Some((id.as_str(), *before)),
                _ => None,
            });
        match action {
            Action::Show { .. } => {
                self.show(key);
                self.tidy();
            }
            Action::Files { count, .. } => {
                self.desk.all.entry(key).or_default().files = count;
            }
            Action::AnswerDraft { answer, .. } => {
                self.desk.all.entry(key).or_default().answer = answer;
            }
            Action::Draft { text, at, .. } => {
                let letters = self.desk.all.entry(key).or_default();
                letters.caret = at.filter(|at| *at < text.encode_utf16().count());
                letters.draft = text;
                letters.name = view.map_or(take(&mut letters.name), |view| view.row.title.clone());
            }
            Action::Place { at, .. } => {
                if at.len() <= PLACE && !lost {
                    self.desk.all.entry(key).or_default().place = at;
                }
            }
            Action::Dismiss { id, .. } => {
                // Of one that is on its way for the first time it is soon known.
                if (lost || under.all(|(it, before)| it != id || before))
                    && let Some(letters) = self.desk.all.get_mut(&key)
                {
                    letters.out.retain(|out| out.id != id);
                }
            }
            Action::Again { id, age, .. } => {
                let is_under = under.any(|(it, _)| it == id);
                let out = self.desk.head(&key).filter(|out| out.id == id);
                if let Some(out) = out.filter(|_| !is_under && !lost) {
                    out.entered = self.now.saturating_sub(age);
                    view.into_iter().for_each(|view| view.rests = false);
                }
            }
            Action::Prompt {
                text,
                queue,
                age,
                attached,
                ..
            } => {
                let target = view.as_ref().map(|view| view.target.clone());
                let more = match &target {
                    None => TARGET,
                    Some(target) => ID.saturating_sub(target.node.len()),
                };
                let request = Request {
                    target: target.unwrap_or_else(|| list("").target),
                    op: Op::Submit {
                        attached: attached.clone(),
                        continues: None,
                        id: id.clone(),
                        text: text.clone(),
                        from: Origin::Person,
                        queue,
                    },
                };
                let size = serde_json::to_vec(&request).map_or(usize::MAX, |it| it.len());
                let is_long = size.saturating_add(more) > MAX_REQUEST;
                let letters = self.desk.all.entry(key).or_default();
                letters.name = view.map_or(take(&mut letters.name), |view| view.row.title.clone());
                // The draft ends with the message that it was.
                if letters.draft == text {
                    letters.draft.clear();
                }
                letters.out.push(Out {
                    id,
                    attached,
                    text,
                    queue,
                    entered: self.now.saturating_sub(age),
                    tried: false,
                    why: is_long.then(|| "not sent, as it is too long".to_owned()),
                    end: is_long.then_some(End::Refused),
                });
                if lost {
                    letters.lose();
                }
            }
            Action::Older { .. } => {
                if let Some(view) = view {
                    view.older = true;
                }
            }
            Action::Companion { .. } => {
                let Some(view) = view else {
                    self.say("You still talk to the one before, as this agent is not there.");
                    return true;
                };
                let (target, name) = (view.target.clone(), view.row.title.clone());
                let mut sessions = self.sessions.iter();
                let machine = sessions.find(|it| it.node == target.node);
                let machine = machine.map_or("", |it| it.name.as_str());
                self.picked = Some((target, format!("{name} on {machine}")));
            }
            Action::Whole { id, .. } => {
                match view.as_mut().and_then(|it| it.reader.at().cloned()) {
                    Some(at) => {
                        let whole = view.map(|view| &mut view.whole);
                        if let Some(whole) = whole.filter(|all| all.iter().all(|it| it.id != id)) {
                            let text = String::new();
                            whole.push(Whole { id, at, text });
                        }
                    }
                    None => self.tells.push(no_whole(key, id)),
                }
            }
            Action::Stop { turn, .. } => {
                let run = view.as_ref().and_then(|view| view.reader.at());
                let named = turn.rsplit_once(' ');
                let named = named.filter(|(named, _)| run.is_some_and(|at| at.run == *named));
                match (named.and_then(|(_, turn)| turn.parse().ok()), view) {
                    (Some(turn), Some(view)) => {
                        let target = view.target.clone();
                        let op = Op::Cancel { id, turn };
                        self.commands.push(Request { target, op });
                    }
                    _ => self.say("Not stopped: that turn is over already."),
                }
            }
        }
        true
    }

    /// Ends the messages that the rows of the agent `key` have by now.
    fn settle(&mut self, key: &str) {
        let view = self.views.iter().find(|view| view.key == key);
        let Some((at, view)) = view.and_then(|view| Some((view.reader.at()?, view))) else {
            return;
        };
        let Some(letters) = self.desk.all.get_mut(key) else {
            return;
        };
        letters.out.retain_mut(|out| {
            let Some(End::Arrived(through)) = &out.end else {
                return true;
            };
            let mut rows = view.reader.rows().iter();
            let is_read = through.run == at.run && through.at <= at.at;
            if is_read || rows.any(|row| row.sent.as_ref() == Some(&out.id)) {
                return false;
            }
            if through.run != at.run {
                let why = "its session began anew since, and it is not seen there";
                out.why = Some(why.to_owned());
            }
            true
        });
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
        if asked.op != Op::ListAbout && matches!(reply, Ok(Reply::Rejected(Reject::Busy))) {
            return;
        }
        // A lost link belongs to the machine, even if the person switches agents.
        if reply.is_err() {
            session.why = Some("not reachable, reconnecting".to_owned());
        }
        if asked.op == Op::ListAbout {
            session.list = false;
            let node = session.node.clone();
            return self.listed(&node, reply);
        }
        let mut views = self.views.iter_mut();
        let Some(view) = views.find(|view| view.target == asked.target) else {
            return;
        };
        let key = view.key.clone();
        let (told, all) = match &asked.op {
            Op::Read { .. } => read(view, asked, reply),
            Op::Older { .. } => older(view, asked, reply),
            _ => (whole(view, asked, reply), false),
        };
        let shown = self.desk.shown.as_ref() == Some(&key);
        // Those name their agent, and somebody waits for them there.
        let named = |tell: &Tell| matches!(tell, Tell::Older { .. } | Tell::Whole { .. });
        let told = told.into_iter().filter(|tell| shown || named(tell));
        self.tells.extend(told);
        self.settle(&key);
        if all && shown {
            let chat = self.chat();
            self.tells.push(chat);
        }
    }

    /// Takes the list of the agents of the machine `node`.
    fn listed(&mut self, node: &str, reply: Result<Reply, Lost>) {
        let mut sessions = self.sessions.iter_mut();
        let Some(here) = sessions.find(|it| it.node == node) else {
            return;
        };
        let groups = match reply {
            Ok(Reply::Agents { session, agents }) => vec![(session, agents, None)],
            Ok(Reply::Sessions(rows)) => {
                let names = SessionRow::names(&rows);
                let alone = rows.len() == 1;
                let named = rows.into_iter().zip(names);
                let named = named.map(|(row, name)| {
                    // The id of the only one tells nobody anything.
                    let says = !alone || name != row.id;
                    let called = (
                        name,
                        row.incarnation,
                        says,
                        row.fox,
                        row.tree,
                        row.why,
                        row.commands,
                    );
                    (row.id, row.agents, Some(called))
                });
                named.collect()
            }
            Ok(Reply::Rejected(Reject::Denied)) => {
                here.why = Some("not allowed".into());
                here.listed = true;
                self.keep(|view| !view.is_on(node));
                self.tidy();
                return;
            }
            Ok(Reply::Rejected(reject)) => {
                here.why = Some(why(&reject).into());
                return;
            }
            Ok(_) => {
                here.why = Some("not understood".into());
                return;
            }
            Err(_) => return,
        };
        here.listed = true;
        here.why = None;
        self.keep(|view| {
            !view.is_on(node)
                || groups.iter().any(|(id, rows, _)| {
                    view.target.session == *id
                        && rows.iter().any(|row| row.agent == view.target.agent)
                })
        });
        for (session, rows, called) in groups {
            let (name, incarnation, says, fox, tree, stale, commands) = called.unwrap_or_default();
            // One whose agent is not listed is as any other.
            let above = |agent: &str| {
                let of = tree.get(agent).filter(|of| of.as_str() != agent)?;
                let listed = rows.iter().any(|row| row.agent == *of);
                listed.then(|| of.clone())
            };
            let of: BTreeMap<String, String> = (rows.iter())
                .filter_map(|row| Some((row.agent.clone(), above(&row.agent)?)))
                .collect();
            let single = rows.len() == of.len() + 1;
            for mut row in rows {
                let of = of.get(&row.agent).map(|of| {
                    key(&Target {
                        node: node.to_owned(),
                        session: session.clone(),
                        agent: of.clone(),
                    })
                });
                // A helper is beside its agent, whose name has the session's.
                if says && of.is_none() {
                    row.title = match single {
                        true => name.clone(),
                        // Without a name or a word of its own, the session's tell most.
                        false if matches!(row.title.as_str(), "agent" | "new agent") => {
                            format!("{name} / {}", row.title)
                        }
                        // Else the folder is enough, as the row has room for some words.
                        false => {
                            let folder = name.split(" · ").next().unwrap_or(&name);
                            format!("{folder} / {}", row.title)
                        }
                    };
                }
                let target = Target {
                    node: node.to_owned(),
                    session: session.clone(),
                    agent: row.agent.clone(),
                };
                let key = key(&target);
                self.names.insert(key.clone(), row.title.clone());
                if let Some(letters) = self.desk.all.get_mut(&key) {
                    letters.name.clone_from(&row.title);
                }
                let (name, incarnation) = (name.clone(), incarnation.clone());
                let next = match of {
                    Some(_) => 0,
                    None => self.views.iter().map(|view| view.number).max().unwrap_or(0) + 1,
                };
                let shown = self.desk.shown.as_ref() == Some(&key);
                match self.views.iter_mut().find(|view| view.key == key) {
                    Some(view) => {
                        let works = |row: &AgentRow| {
                            matches!(row.state, AgentState::Working | AgentState::Asking)
                        };
                        view.unseen |= works(&view.row) && !works(&row) && !shown;
                        view.commands = commands;
                        view.stale.clone_from(&stale);
                        view.fox.clone_from(&fox);
                        if view.of != of {
                            (view.of, view.number) = (of, next);
                        }
                        (view.row, view.session, view.incarnation) = (row, name, incarnation);
                    }
                    None => self.views.push(View {
                        // One in sight is read at once.
                        read: shown,
                        of,
                        number: next,
                        commands,
                        stale: stale.clone(),
                        fox: fox.clone(),
                        session: name,
                        incarnation,
                        ..View::new(key, target, row)
                    }),
                }
            }
        }
        self.tidy();
    }

    /// Takes what came of a command.
    fn commanded(&mut self, asked: &Request, reply: Result<Reply, Lost>) {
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
            let shown = self.desk.shown.as_ref();
            for view in self.views.iter_mut().filter(|it| Some(&it.key) == shown) {
                view.read = true;
            }
            return;
        }
        let Some(at) = self.under.iter().position(|(it, _)| it == asked) else {
            return;
        };
        let (_, before) = self.under.remove(at);
        let (Op::Submit { id, .. }, key) = (&asked.op, key(&asked.target)) else {
            return;
        };
        let Some(out) = self.desk.find(&key, id) else {
            return;
        };
        let mut rests = false;
        let known = match reply {
            Ok(Reply::Accepted { through }) => {
                out.end = Some(End::Arrived(through));
                None
            }
            // It is there, or not, and nobody can say.
            Ok(Reply::Rejected(Reject::Uncertain)) => {
                out.entered = 0;
                Some(why(&Reject::Uncertain))
            }
            Ok(Reply::Rejected(Reject::Busy)) | Err(Lost::Unsent) if !before => {
                (out.tried, rests) = (false, true);
                None
            }
            Ok(Reply::Rejected(Reject::Busy)) | Err(_) => {
                rests = true;
                Some("the link was lost")
            }
            Ok(Reply::Rejected(reject)) if !before => {
                out.end = Some(End::Refused);
                Some(why(&reject))
            }
            // An earlier try may have arrived. A refusal is of this one only.
            Ok(_) => {
                out.entered = 0;
                Some("it may have arrived, and now it is refused")
            }
        };
        out.why = known.map(str::to_owned);
        for view in self.views.iter_mut().filter(|view| view.key == key) {
            (view.rests, view.read) = (rests, view.read || !rests);
        }
        self.tidy();
    }
}

/// Takes what is new in a conversation. What the page is told of it, or that it is
/// to be told all.
fn read(view: &mut View, asked: &Request, reply: Result<Reply, Lost>) -> (Option<Tell>, bool) {
    view.read = false;
    view.why = match &reply {
        Ok(Reply::Rejected(reject)) => Some(why(reject).to_owned()),
        Err(_) => return (None, false),
        Ok(_) => None,
    };
    let (Ok(reply), None) = (reply, &view.why) else {
        return (None, false);
    };
    match view.reader.take(asked, reply) {
        // It does not fit what is here, so all is read again.
        None => {
            view.reader = Reader::new(view.target.clone());
            (None, false)
        }
        Some(Change::Nothing) => (None, false),
        Some(Change::From(at)) => {
            let rows = view.reader.rows().get(at..).unwrap_or_default().to_vec();
            let target = view.key.clone();
            (Some(Tell::Rows { target, at, rows }), false)
        }
        Some(Change::All | Change::Above(_)) => (None, true),
    }
}

/// Takes rows that go above the others, as [`read`] does.
fn older(view: &mut View, asked: &Request, reply: Result<Reply, Lost>) -> (Option<Tell>, bool) {
    let reply = match reply {
        // Once it is up to date it asks again.
        Ok(Reply::Rejected(Reject::Stale)) => {
            view.read = true;
            return (None, false);
        }
        Err(_) => return (None, false),
        Ok(reply) => reply,
    };
    view.older = false;
    let Some(Change::Above(above)) = view.reader.take(asked, reply) else {
        return (None, true);
    };
    let told = Tell::Older {
        target: view.key.clone(),
        first: view.reader.first(),
        rows: view.reader.rows().get(..above).unwrap_or_default().to_vec(),
    };
    (Some(told), false)
}

/// Takes a part of a row.
fn whole(view: &mut View, asked: &Request, reply: Result<Reply, Lost>) -> Option<Tell> {
    let Op::Whole { at, row, from } = &asked.op else {
        return None;
    };
    // It may be there no more, or wanted anew.
    let fits = |it: &Whole| it.id == *row && it.at == *at && it.text.len() == *from;
    let found = view.whole.iter().position(fits)?;
    let mut part = view.whole.remove(found);
    let row = match reply {
        Ok(Reply::Part { text, more }) => {
            part.text.push_str(&text);
            if more && !text.is_empty() && part.text.len() <= LONGEST {
                view.whole.insert(0, part);
                return None;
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
    Some(Tell::Whole {
        target: view.key.clone(),
        id: part.id,
        row,
        why,
    })
}
