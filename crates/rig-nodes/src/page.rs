//! What stands between the links and a page that shows agents. It tells the
//! page what to show, takes what the page asks for, and keeps all that must
//! outlive the page: cursors, drafts, and the messages on their way. It has no
//! clock and no network, so a shell in any engine runs it.
//!
//! ```
//! use rig_nodes::{Action, Page};
//!
//! let mut page = Page::default();
//! let (id, name, pairing) = ("its id", "laptop", "1");
//! page.machines(vec![(id.to_owned(), name.to_owned(), pairing.to_owned())]);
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
/// The most agents of machines that are not paired any more.
const OUT: usize = 64;

/// What a page can ask. `target` is a key that it was told. `Companion` has the
/// fox and the voice talk to that agent.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(tag = "t", rename_all = "snake_case", deny_unknown_fields)]
pub enum Action {
    /// With `queue` a busy agent gets it after its turn.
    Prompt {
        target: String,
        text: String,
        #[serde(default)]
        queue: bool,
    },
    Draft {
        target: String,
        text: String,
    },
    Show {
        target: String,
    },
    Stop {
        target: String,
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
    /// Whether this may have changed since.
    pub old: bool,
}

/// A message that is not among the rows yet.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Message {
    pub text: String,
    pub state: Sending,
    pub why: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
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

/// The key of an agent for the page. It says nothing, and is the same one after a
/// restart, but not once its machine was paired anew.
fn key(target: &Target, pairing: &str) -> String {
    let words = [&target.node, &target.session, &target.agent];
    let bytes = words.into_iter().flat_map(|word| word.bytes().chain([0]));
    let hash = bytes.fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
    });
    format!("k{pairing}{hash:016x}")
}

/// The pairing in a key that [`key`] made.
fn pairing(key: &str) -> Option<&str> {
    let all = key.strip_prefix('k')?;
    let (pairing, hash) = all.split_at_checked(all.len().checked_sub(16)?)?;
    let hex = |byte: u8| byte.is_ascii_hexdigit();
    (!pairing.is_empty() && hash.bytes().all(hex)).then_some(pairing)
}

/// A machine, of which one session can be reached. It is asked one question at a
/// time.
struct Session {
    node: String,
    pairing: String,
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
    /// `None` for one that was never sent.
    request: Option<Request>,
    text: String,
    state: Sending,
    why: Option<String>,
    /// Whether a try may have arrived. It is tried again, with the same id.
    lost: bool,
    /// The rows have it from here on.
    through: Option<Cursor>,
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
    /// Its machine is not paired any more, so nothing goes there under this key.
    out: bool,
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
            out: false,
            read: false,
            older: false,
            whole: Vec::new(),
            draft: String::new(),
            place: String::new(),
            sent: Vec::new(),
            why: None,
        }
    }

    /// One of a machine that is not paired any more, of which only this is known.
    fn lost(key: String) -> Self {
        let target = Target {
            node: String::new(),
            session: String::new(),
            agent: String::new(),
        };
        Self {
            gone: true,
            out: true,
            ..Self::new(key, target, "an agent".to_owned())
        }
    }

    fn is_on(&self, node: &str) -> bool {
        !self.out && self.target.node == node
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

    fn pending(&self) -> Vec<Message> {
        let pending = self.sent.iter().map(|sent| Message {
            text: sent.text.clone(),
            state: sent.state,
            why: sent.why.clone(),
        });
        pending.collect()
    }

    /// Drops the messages that the rows have by now.
    fn settle(&mut self) {
        let Some(at) = self.reader.at() else { return };
        self.sent.retain(|sent| {
            let through = sent.through.as_ref();
            through.is_none_or(|through| through.run == at.run && through.at > at.at)
        });
    }

    fn refuse(&mut self, text: String, why: &str) {
        self.sent.push(Sent {
            request: None,
            text,
            state: Sending::Refused,
            why: Some(why.to_owned()),
            lost: false,
            through: None,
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
            node: session.map_or_else(|| "not paired".to_owned(), |it| it.name.clone()),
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
    /// The drafts of agents that are not in the list yet.
    drafts: BTreeMap<String, String>,
    commands: Vec<Request>,
    tells: Vec<Tell>,
    world: Option<Tell>,
    companion: Option<Target>,
    picked: Option<(Target, String)>,
}

impl Page {
    /// The machines there are: the id of each, what the person calls it, and a
    /// word that is another one each time it is paired.
    ///
    /// Nothing that was read of one that is not among them stays. What the
    /// person wrote to it stays in sight, and is never sent, also if the machine
    /// is paired again.
    pub fn machines(&mut self, machines: Vec<(String, String, String)>) {
        let stays = |it: &Session| {
            let mut all = machines.iter();
            all.any(|(node, _, pairing)| *node == it.node && *pairing == it.pairing)
        };
        let (stay, out): (Vec<_>, Vec<_>) = take(&mut self.sessions).into_iter().partition(stays);
        self.sessions = stay;
        for session in out {
            self.take_out(&session.node);
        }
        for (node, name, pairing) in machines {
            if let Some(known) = self.sessions.iter_mut().find(|it| it.node == node) {
                known.name = name;
                continue;
            }
            self.sessions.push(Session {
                node,
                pairing,
                session: String::new(),
                name,
                why: None,
                list: true,
                under: None,
                rests: false,
            });
        }
        // Typed before Rig began anew, for a machine that was taken out since.
        let keys = self.drafts.keys().filter(|key| self.is_out(key));
        for key in keys.cloned().collect::<Vec<_>>() {
            let draft = self.drafts.remove(&key).unwrap_or_default();
            let view = View::lost(key);
            self.views.push(View { draft, ..view });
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
            view.out = true;
            for sent in &mut view.sent {
                let Some(request) = sent.request.take() else {
                    continue;
                };
                let (state, why) = match unsent.contains(&request) {
                    true => (Sending::Refused, "not sent, as it is not paired any more"),
                    false => (
                        Sending::Unknown,
                        "it may have arrived, and is not paired any more",
                    ),
                };
                (sent.state, sent.why) = (state, Some(why.to_owned()));
                (sent.lost, sent.through) = (false, None);
                if let Op::Submit { id, .. } = request.op {
                    self.tells.push(Tell::Settled { id });
                }
            }
            if self.shown.as_ref() == Some(&view.key) {
                self.tells.push(view.chat());
            }
        }
    }

    /// Whether `key` is of a machine that is not paired any more, or was paired
    /// anew since.
    fn is_out(&self, key: &str) -> bool {
        let known = |pairing: &str| self.sessions.iter().any(|it| it.pairing == pairing);
        !self.sessions.is_empty() && pairing(key).is_some_and(|pairing| !known(pairing))
    }

    /// Drops the agents that are gone, but for the one in sight, the one the
    /// person talks to, and those that have words of the person.
    fn tidy(&mut self) {
        let (shown, companion) = (&self.shown, &self.companion);
        self.views.retain(|view| {
            let own = !view.draft.is_empty() || !view.sent.is_empty();
            let picked = companion.as_ref() == Some(&view.target);
            !view.gone || own || picked || shown.as_ref() == Some(&view.key)
        });
    }

    /// What the person typed and did not send, by the key of the agent.
    pub fn drafts(&self) -> BTreeMap<String, String> {
        let mut drafts = self.drafts.clone();
        for view in self.views.iter().filter(|view| !view.draft.is_empty()) {
            drafts.insert(view.key.clone(), view.draft.clone());
        }
        drafts
    }

    /// Takes the drafts that an earlier page had.
    pub fn remember(&mut self, drafts: BTreeMap<String, String>) {
        self.drafts = drafts;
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
        let mut views = self.views.iter();
        let view = views.find(|view| !view.out && view.target == *target)?;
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
        let mut asks = take(&mut self.commands);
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
        let agents = self.views.iter().map(|view| {
            let session = self.sessions.iter().find(|session| view.is_in(session));
            view.agent(session)
        });
        Tell::World {
            nodes: nodes.collect(),
            agents: agents.collect(),
            companion: self.companion.as_ref().map(|it| self.companion_key(it)),
        }
    }

    /// The key of whom the person talks to, also if it is not there. Empty if
    /// its machine is not.
    fn companion_key(&self, target: &Target) -> String {
        if let Some(key) = self.key(target) {
            return key.to_owned();
        }
        if let Some(view) = self.views.iter().find(|view| view.target == *target) {
            return view.key.clone();
        }
        let mut sessions = self.sessions.iter();
        let session = sessions.find(|it| it.node == target.node);
        session.map_or_else(String::new, |it| key(target, &it.pairing))
    }

    fn view(&mut self, key: &str) -> Option<&mut View> {
        self.views.iter_mut().find(|view| view.key == key)
    }

    fn shown(&mut self) -> Option<&mut View> {
        let key = self.shown.clone()?;
        self.view(&key)
    }

    /// Does what the page asks. `id` is for a command: a new one, or that of a
    /// message which may have been sent before. `false` if the page names an
    /// agent it was not told of, which can still come. One of a machine that is
    /// not paired any more is shown as gone, with the person's words.
    pub fn act(&mut self, action: Action, id: String) -> bool {
        let (Action::Prompt { target, .. }
        | Action::Draft { target, .. }
        | Action::Show { target }
        | Action::Stop { target }
        | Action::Place { target, .. }
        | Action::Older { target }
        | Action::Whole { target, .. }
        | Action::Companion { target }) = &action;
        let key = target.clone();
        if self.view(&key).is_none() && self.is_out(&key) {
            let wanted = match &action {
                Action::Prompt { text, .. } | Action::Draft { text, .. } => !text.is_empty(),
                Action::Show { .. } => true,
                _ => false,
            };
            if !wanted || self.views.iter().filter(|view| view.out).count() >= OUT {
                return true;
            }
            self.views.push(View::lost(key.clone()));
        }
        if let Action::Show { .. } = action
            && let Some(before) = self.shown().filter(|view| view.out && view.key != key)
        {
            // The person saw what became of them.
            before.sent.clear();
        }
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
            Action::Place { at, .. } => {
                if at.len() <= PLACE {
                    view.place = at;
                }
            }
            Action::Older { .. } => view.older = true,
            Action::Companion { .. } if view.gone => {}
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
            Action::Stop { .. } => {
                if let Some(turn) = view.reader.turn().filter(|_| !view.gone) {
                    let target = view.target.clone();
                    let op = Op::Cancel { id, turn };
                    self.commands.push(Request { target, op });
                }
            }
            Action::Prompt { text, queue, .. } => {
                let known = |sent: &Sent| match sent.request.as_ref().map(|it| &it.op) {
                    Some(Op::Submit { id: it, .. }) => *it == id,
                    _ => false,
                };
                if view.sent.iter().any(known) {
                    return true;
                }
                // With the message, or a page that replaces this one would offer
                // it again. What was refused is read by now.
                view.draft.clear();
                let out = view.out;
                view.sent.retain(|it| out || it.state != Sending::Refused);
                let op = Op::Submit {
                    id: id.clone(),
                    text: text.clone(),
                    from: Origin::Person,
                    queue,
                };
                let target = view.target.clone();
                let request = Request { target, op };
                let size = serde_json::to_vec(&request).map_or(usize::MAX, |it| it.len());
                let refused = match (view.gone, size > MAX_REQUEST) {
                    (true, _) => Some("not sent, as the agent is no longer there"),
                    (_, true) => Some("not sent, as it is too long"),
                    _ => None,
                };
                if let Some(why) = refused {
                    view.refuse(text, why);
                    self.tells.push(Tell::Settled { id });
                } else {
                    view.sent.push(Sent {
                        request: Some(request.clone()),
                        text,
                        state: Sending::Sending,
                        why: None,
                        lost: false,
                        through: None,
                    });
                    self.commands.push(request);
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
            let pending = view.pending();
            self.tells.push(Tell::Pending { pending });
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
        let Some(view) = views.find(|view| !view.out && view.target == asked.target) else {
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
        let (session, pairing) = (here.session.clone(), here.pairing.clone());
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
        self.tidy();
        for row in rows {
            let target = Target {
                node: node.to_owned(),
                session: session.clone(),
                agent: row.agent.clone(),
            };
            let key = key(&target, &pairing);
            self.views.push(View {
                draft: self.drafts.remove(&key).unwrap_or_default(),
                row: Some(row.clone()),
                ..View::new(key, target, row.title)
            });
        }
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
        let Some(view) = views.find(|view| !view.out && view.target == asked.target) else {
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
            at,
            rows: view.reader.rows().get(at..).unwrap_or_default().to_vec(),
        }),
        Some(Change::All | Change::Above(_)) => Some(view.chat()),
    };
    let waited = view.sent.len();
    view.settle();
    let pending = (view.sent.len() != waited).then(|| Tell::Pending {
        pending: view.pending(),
    });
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
