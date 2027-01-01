//! What stands between the links and a page that shows agents. It tells the
//! page what to show, takes what the page asks for, and keeps all that must
//! outlive the page: cursors, drafts, and the messages on their way. It has no
//! clock and no network, so a shell in any engine runs it.
//!
//! ```
//! use rig_nodes::{Action, Page};
//!
//! let mut page = Page::default();
//! page.join("node", "session", "laptop");
//! page.round();
//! assert_eq!(page.asks().len(), 1, "for the agents of the session");
//! ```

use std::mem::take;

use serde::{Deserialize, Serialize};

use crate::{
    AgentRow, AgentState, CallStatus, Cursor, MAX_REQUEST, Op, Origin, Reader, Reject, Reply,
    Request, Row, RowKind, Target,
};

#[cfg(test)]
mod tests;

/// The most of one row that is fetched for the page.
const LONGEST: usize = 8 * 1024 * 1024;
/// The most the page can keep with a conversation as its place.
const PLACE: usize = 100;

/// What a page can ask. `target` is a key that it was told.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(tag = "t", rename_all = "snake_case", deny_unknown_fields)]
pub enum Action {
    Prompt { target: String, text: String },
    Draft { target: String, text: String },
    Show { target: String },
    Stop { target: String },
    Place { target: String, at: String },
    Older { target: String },
    Whole { target: String, id: String },
}

/// What a page is told.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(tag = "t", rename_all = "snake_case")]
pub enum Tell {
    /// The machines and their agents.
    World {
        nodes: Vec<Machine>,
        agents: Vec<Agent>,
    },
    /// The conversation to show. `first` rows are above `items`.
    Chat {
        target: Option<String>,
        draft: String,
        place: String,
        first: usize,
        items: Vec<Item>,
        pending: Vec<Message>,
    },
    /// In place of all from `at` on, counted from the first row the page has.
    Items {
        at: usize,
        items: Vec<Item>,
    },
    /// To go above the rows of `target`, of which `first` are missing then.
    Older {
        target: String,
        first: usize,
        items: Vec<Item>,
    },
    /// All of a row that was cut, or `why` not.
    Whole {
        target: String,
        id: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        item: Option<Item>,
        #[serde(skip_serializing_if = "Option::is_none")]
        why: Option<String>,
    },
    /// The messages that are not among the rows yet.
    Pending {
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
    pub name: String,
    pub status: String,
    pub state: &'static str,
    pub busy: bool,
    /// Whether this may have changed since.
    pub old: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Item {
    pub id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub by: Option<String>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub cut: bool,
    #[serde(flatten)]
    pub body: Body,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(tag = "k", rename_all = "snake_case")]
pub enum Body {
    User {
        text: String,
    },
    Text {
        text: String,
    },
    Thought {
        text: String,
    },
    Tool {
        name: String,
        args: String,
        output: Option<String>,
        status: CallStatus,
    },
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

fn item(row: &Row) -> Item {
    let text = row.text.clone();
    let mut by = row.by.clone();
    let body = match (row.kind, &row.call) {
        (_, Some(call)) => Body::Tool {
            name: call.tool.clone(),
            args: call.arguments.clone(),
            output: (!text.is_empty()).then_some(text),
            status: call.status,
        },
        (RowKind::Waiting, _) => {
            by = Some(by.map_or("waiting".to_owned(), |by| format!("{by}, waiting")));
            Body::User { text }
        }
        (RowKind::User | RowKind::Report, _) => Body::User { text },
        (RowKind::Agent, _) => Body::Text { text },
        (RowKind::Summary, _) => {
            by = Some("summary of the above".to_owned());
            Body::Thought { text }
        }
        (RowKind::Tool | RowKind::Notice, _) => Body::Thought { text },
    };
    Item {
        id: row.id.clone(),
        by,
        cut: row.cut,
        body,
    }
}

fn items(rows: &[Row]) -> Vec<Item> {
    rows.iter().map(item).collect()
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

/// A session of a machine. It is asked one question at a time.
struct Session {
    node: String,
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
    reader: Reader,
    /// What to ask for: what is new, older rows, and all of one.
    read: bool,
    older: bool,
    whole: Option<Whole>,
    draft: String,
    place: String,
    sent: Vec<Sent>,
    why: Option<String>,
}

impl View {
    fn is_in(&self, session: &Session) -> bool {
        self.target.node == session.node && self.target.session == session.session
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
            items: items(self.reader.rows()),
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
            node: session.map_or_else(String::new, |session| session.name.clone()),
            name: self.name.clone(),
            status: match old && row.is_some() {
                true => format!("{status}, not up to date"),
                false => status,
            },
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
    /// How many keys there were.
    keys: u64,
    commands: Vec<Request>,
    tells: Vec<Tell>,
    world: Option<Tell>,
}

impl Page {
    /// Adds the agents of a session. `name` is what the person calls the
    /// machine `node`.
    pub fn join(&mut self, node: &str, session: &str, name: &str) {
        self.sessions.push(Session {
            node: node.to_owned(),
            session: session.to_owned(),
            name: name.to_owned(),
            why: None,
            list: false,
            under: None,
            rests: false,
        });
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
        let mut asks = take(&mut self.commands);
        let shown = self.shown.clone();
        for session in &mut self.sessions {
            if session.under.is_some() || session.rests {
                continue;
            }
            let view = self.views.iter_mut();
            let view = view
                .filter(|view| view.is_in(session) && !view.gone)
                .find(|view| Some(&view.key) == shown.as_ref());
            let asks_for = |view: &View| {
                let op = |op| Request {
                    target: view.target.clone(),
                    op,
                };
                let whole = view.whole.as_ref().map(|whole| {
                    op(Op::Whole {
                        at: whole.at.clone(),
                        row: whole.id.clone(),
                        from: whole.text.len(),
                    })
                });
                let older = view.reader.older().filter(|_| view.older);
                let list = session.list.then(|| op(Op::List));
                let read = view.read.then(|| view.reader.next());
                read.or(list).or(older).or(whole)
            };
            session.under = match view {
                Some(view) => asks_for(&*view),
                None => session.list.then(|| Request {
                    target: Target {
                        node: session.node.clone(),
                        session: session.session.clone(),
                        agent: String::new(),
                    },
                    op: Op::List,
                }),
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
            items: Vec::new(),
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
        }
    }

    fn view(&mut self, key: &str) -> Option<&mut View> {
        self.views.iter_mut().find(|view| view.key == key)
    }

    fn shown(&mut self) -> Option<&mut View> {
        let key = self.shown.clone()?;
        self.view(&key)
    }

    /// Does what the page asks. `id` is a new one, for a command. `false` if
    /// the page names an agent it was not told of.
    pub fn act(&mut self, action: Action, id: String) -> bool {
        let (Action::Prompt { target, .. }
        | Action::Draft { target, .. }
        | Action::Show { target }
        | Action::Stop { target }
        | Action::Place { target, .. }
        | Action::Older { target }
        | Action::Whole { target, .. }) = &action;
        let key = target.clone();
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
            Action::Whole { id, .. } => match view.reader.at().cloned() {
                Some(at) if !view.gone => {
                    let text = String::new();
                    view.whole = Some(Whole { id, at, text });
                }
                _ => self.tells.push(Tell::Whole {
                    target: key,
                    id,
                    item: None,
                    why: Some("no longer there".to_owned()),
                }),
            },
            Action::Stop { .. } => {
                if let Some(turn) = view.reader.turn().filter(|_| !view.gone) {
                    let target = view.target.clone();
                    let op = Op::Cancel { id, turn };
                    self.commands.push(Request { target, op });
                }
            }
            Action::Prompt { text, .. } => {
                // With the message, or a page that replaces this one would offer
                // it again. What was refused is read by now.
                view.draft.clear();
                view.sent.retain(|sent| sent.state != Sending::Refused);
                let op = Op::Submit {
                    id,
                    text: text.clone(),
                    from: Origin::Person,
                    queue: false,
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
        if asked.op == Op::List {
            session.list = false;
            let (node, name) = (session.node.clone(), session.session.clone());
            return self.listed(&node, &name, reply);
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
        self.tells.extend(told.into_iter().filter(|_| shown));
    }

    /// Takes the list of the agents of a session.
    fn listed(&mut self, node: &str, session: &str, reply: Result<Reply, Lost>) {
        let (rows, problem) = match reply {
            Ok(Reply::Agents(rows)) => (Some(rows), None),
            Ok(Reply::Rejected(Reject::Denied)) => (Some(Vec::new()), Some("not allowed")),
            Ok(Reply::Rejected(reject)) => (None, Some(why(&reject))),
            Ok(_) => (None, Some("not understood")),
            Err(_) => (None, Some("not reachable")),
        };
        let here = |target: &Target| target.node == node && target.session == session;
        for it in &mut self.sessions {
            if it.node == node && it.session == session {
                it.why = problem.map(str::to_owned);
            }
        }
        let Some(mut rows) = rows else { return };
        for view in self.views.iter_mut().filter(|view| here(&view.target)) {
            let at = rows.iter().position(|row| row.agent == view.target.agent);
            if let Some(row) = at.map(|at| rows.remove(at)) {
                view.read |= view.gone;
                (view.name, view.gone) = (row.title.clone(), false);
                view.row = Some(row);
            } else if !view.gone {
                // Nothing that was read of it stays.
                view.reader = Reader::new(view.target.clone());
                (view.gone, view.row, view.why) = (true, None, None);
                (view.older, view.whole) = (false, None);
                if self.shown.as_ref() == Some(&view.key) {
                    self.tells.push(view.chat());
                }
            }
        }
        let shown = &self.shown;
        self.views.retain(|view| {
            let own = !view.draft.is_empty() || !view.sent.is_empty();
            !view.gone || own || shown.as_ref() == Some(&view.key)
        });
        for row in rows {
            self.keys += 1;
            let target = Target {
                node: node.to_owned(),
                session: session.to_owned(),
                agent: row.agent.clone(),
            };
            self.views.push(View {
                key: format!("k{}", self.keys),
                reader: Reader::new(target.clone()),
                target,
                name: row.title.clone(),
                row: Some(row),
                gone: false,
                read: false,
                older: false,
                whole: None,
                draft: String::new(),
                place: String::new(),
                sent: Vec::new(),
                why: None,
            });
        }
        // The session can be reached, so what may be lost is told again.
        let mut again = Vec::new();
        for view in self.views.iter_mut().filter(|view| here(&view.target)) {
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
        (sent.state, sent.why) = (state, problem.map(str::to_owned));
        view.settle();
        let key = view.key.clone();
        self.tell_pending(&key);
    }
}

/// Takes what is new in a conversation.
fn read(view: &mut View, asked: &Request, reply: Result<Reply, Lost>) -> Vec<Tell> {
    view.read = false;
    let (had, rows) = (view.reader.first(), view.reader.rows().len());
    let from = match &reply {
        Ok(Reply::Delta { at, .. }) => at.checked_sub(had),
        _ => None,
    };
    view.why = match reply {
        Ok(Reply::Rejected(reject)) => Some(why(&reject).to_owned()),
        Err(_) => Some("not reachable".to_owned()),
        Ok(reply) => {
            if !view.reader.take(asked, reply) {
                // It does not fit what is here, so all is read again.
                view.reader = Reader::new(view.target.clone());
                return Vec::new();
            }
            None
        }
    };
    if view.why.is_some() {
        return Vec::new();
    }
    let waited = view.sent.len();
    view.settle();
    let now = view.reader.rows();
    let changed = match from {
        // It begins above what the page has, or the page has nothing of it.
        None => vec![view.chat()],
        Some(at) if at == rows && now.len() == rows => Vec::new(),
        Some(at) => vec![Tell::Items {
            at,
            items: items(now.get(at..).unwrap_or_default()),
        }],
    };
    let pending = (view.sent.len() != waited).then(|| Tell::Pending {
        pending: view.pending(),
    });
    changed.into_iter().chain(pending).collect()
}

/// Takes rows that go above the others.
fn older(view: &mut View, asked: &Request, reply: Result<Reply, Lost>) -> Vec<Tell> {
    let had = view.reader.rows().len();
    match reply {
        // Once it is up to date it asks again.
        Ok(Reply::Rejected(Reject::Stale)) => {
            view.read = true;
            Vec::new()
        }
        Err(_) => Vec::new(),
        Ok(reply) => {
            view.older = false;
            if !view.reader.take(asked, reply) {
                return vec![view.chat()];
            }
            let rows = view.reader.rows();
            vec![Tell::Older {
                target: view.key.clone(),
                first: view.reader.first(),
                items: items(rows.get(..rows.len() - had).unwrap_or_default()),
            }]
        }
    }
}

/// Takes a part of a row.
fn whole(view: &mut View, asked: &Request, reply: Result<Reply, Lost>) -> Vec<Tell> {
    let Op::Whole { at, row, from } = &asked.op else {
        return Vec::new();
    };
    // Another can be wanted by now.
    let fits = |it: &mut Whole| it.id == *row && it.at == *at && it.text.len() == *from;
    let Some(mut part) = view.whole.take_if(fits) else {
        return Vec::new();
    };
    let item = match reply {
        Ok(Reply::Part { text, more }) => {
            part.text.push_str(&text);
            if more && !text.is_empty() && part.text.len() <= LONGEST {
                view.whole = Some(part);
                return Vec::new();
            }
            let row: Option<Row> = serde_json::from_str(&part.text).ok();
            row.filter(|_| !more)
                .map(|row| item(&row))
                .ok_or("It is too long to show here.")
        }
        Ok(Reply::Rejected(Reject::Stale | Reject::Missing)) => Err("It has changed meanwhile."),
        Ok(_) => Err("It cannot be read."),
        Err(_) => Err("The machine is not reachable."),
    };
    let (item, why) = match item {
        Ok(item) => (Some(item), None),
        Err(why) => (None, Some(why.to_owned())),
    };
    vec![Tell::Whole {
        target: view.key.clone(),
        id: part.id,
        item,
        why,
    }]
}
