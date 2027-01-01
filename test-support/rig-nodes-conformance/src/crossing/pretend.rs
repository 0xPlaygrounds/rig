//! A right crossing in one process, or one with a planted fault. It shows that the
//! tests reject what they are for, and is no design to copy.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use super::{Cleanup, Crossing, Owner, Reply, Row, Started, Who};
use crate::scenario::{AgentRef, CallStatus, Role};
use crate::world::{ModelReply, ModelRequest, Said, Ticket, World, Written};

/// A fault of a [`Pretend`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Planted {
    /// Words that are sent again after the daemon died are dispatched again.
    DuplicateDispatch,
    /// Who may ask is looked at as words come, and not as they are taken.
    CachedAuthorization,
    /// A reader of one session gets a row of the other.
    ForeignRow,
    /// A start that is sent again after the daemon died makes another owner.
    SecondOwner,
    /// Sessions end with the daemon, and it starts them again.
    OwnersDieWithDaemon,
    /// A removal says at once that all is gone.
    FalseCleanup,
    /// A new reader gets what waited before the removal.
    StaleFrame,
    /// A call that a crash cut off is shown as done.
    CrashIsDone,
}

impl Planted {
    pub const ALL: [Self; 8] = [
        Self::DuplicateDispatch,
        Self::CachedAuthorization,
        Self::ForeignRow,
        Self::SecondOwner,
        Self::OwnersDieWithDaemon,
        Self::FalseCleanup,
        Self::StaleFrame,
        Self::CrashIsDone,
    ];
}

struct Waiting {
    text: String,
    pairing: usize,
    /// What a cached look said.
    may: bool,
}

struct Session {
    agent: AgentRef,
    pid: u32,
    live: bool,
    still: bool,
    log: Vec<Said>,
    rows: Vec<Row>,
    waits: VecDeque<Waiting>,
    /// The write that runs, and the row of its call.
    runs: Option<(Ticket, usize)>,
    /// What each id was sent with.
    taken: BTreeMap<String, String>,
}

/// See the module.
pub struct Pretend {
    world: World,
    fault: Option<Planted>,
    sessions: BTreeMap<String, Session>,
    starts: BTreeMap<String, String>,
    /// Owners that no session should have.
    extra: Vec<Owner>,
    daemon: bool,
    /// How often the daemon died.
    deaths: usize,
    pairing: usize,
    paired: bool,
    pids: u32,
    again: BTreeSet<String>,
}

impl Pretend {
    pub fn new(world: &World, fault: Option<Planted>) -> Self {
        Self {
            world: world.clone(),
            fault,
            sessions: BTreeMap::new(),
            starts: BTreeMap::new(),
            extra: Vec::new(),
            daemon: true,
            deaths: 0,
            pairing: 0,
            paired: false,
            pids: 100,
            again: BTreeSet::new(),
        }
    }

    fn has(&self, fault: Planted) -> bool {
        self.fault == Some(fault)
    }

    fn pid(&mut self) -> u32 {
        self.pids += 1;
        self.pids
    }

    fn reaches(&self) -> bool {
        self.daemon && self.paired
    }

    fn make(&mut self, id: &str, agent: &AgentRef) -> String {
        if let Some(session) = self.starts.get(id).cloned() {
            if self.has(Planted::SecondOwner) && self.deaths > 0 && self.again.insert(id.into()) {
                let pid = self.pid();
                self.extra.push(Owner {
                    session: session.clone(),
                    incarnation: format!("run {pid}"),
                    pid,
                });
            }
            return session;
        }
        let session = format!("session {}", self.sessions.len() + 1);
        let new = Session {
            agent: agent.clone(),
            pid: self.pid(),
            live: true,
            still: false,
            log: Vec::new(),
            rows: Vec::new(),
            waits: VecDeque::new(),
            runs: None,
            taken: BTreeMap::new(),
        };
        self.sessions.insert(session.clone(), new);
        self.starts.insert(id.to_owned(), session.clone());
        session
    }

    fn take(&mut self, session: &str, id: &str, text: &str) -> Reply {
        let again = self.has(Planted::DuplicateDispatch) && self.deaths > 0;
        let Some(it) = self
            .sessions
            .get_mut(session)
            .filter(|it| it.live && !it.still)
        else {
            return Reply::Lost;
        };
        let receipt = format!("{session} {id}");
        match it.taken.get(id) {
            Some(before) if before != text => return Reply::Conflict,
            Some(_) if !(again && self.again.insert(receipt.clone())) => {
                return Reply::Accepted { receipt };
            }
            _ => {}
        }
        it.taken.insert(id.to_owned(), text.to_owned());
        it.waits.push_back(Waiting {
            text: text.to_owned(),
            pairing: self.pairing,
            may: true,
        });
        Reply::Accepted { receipt }
    }

    fn asks(&mut self, session: &str) {
        let Some(it) = self.sessions.get_mut(session) else {
            return;
        };
        let port = self.world.node(&it.agent.node);
        let context = self.world.context(&it.agent);
        let texts = it.log.iter().map(|said| said.text.as_str());
        let raw: Vec<&str> = [context.as_str()].into_iter().chain(texts).collect();
        let request = ModelRequest {
            agent: it.agent.name.clone(),
            raw: raw.join("\n"),
            messages: it.log.clone(),
            tools: vec!["deploy".into()],
        };
        let mut says = |role, text: String, call: Option<String>, row: Option<CallStatus>| {
            it.log.push(Said {
                role,
                call,
                text: text.clone(),
                status: None,
            });
            it.rows.push(Row { text, call: row });
        };
        match port.model(request) {
            ModelReply::Say { words } => says(Role::Assistant, words.join(" "), None, None),
            ModelReply::Call {
                id, op, payload, ..
            } => {
                let text = format!("deploy {op} {payload}");
                says(Role::Assistant, text, Some(id), Some(CallStatus::Running));
                let ticket = port.write(&it.agent.name, &op, &payload);
                it.runs = Some((ticket, it.rows.len() - 1));
            }
        }
    }

    /// One step of a session that runs.
    fn goes_on(&mut self, session: &str) {
        let (cached, now) = (self.has(Planted::CachedAuthorization), self.pairing);
        let paired = self.paired;
        let Some(it) = self
            .sessions
            .get_mut(session)
            .filter(|it| it.live && !it.still)
        else {
            return;
        };
        if let Some((ticket, row)) = it.runs {
            let port = self.world.node(&it.agent.node);
            let Ok(Written::Done { result }) = port.poll(ticket) else {
                return;
            };
            it.runs = None;
            if let Some(row) = it.rows.get_mut(row) {
                row.call = Some(CallStatus::Done);
            }
            it.log.push(Said {
                role: Role::Tool,
                call: None,
                text: result,
                status: None,
            });
            return self.asks(session);
        }
        while let Some(words) = it.waits.pop_front() {
            let may = paired && words.pairing == now || cached && words.may;
            if !may {
                continue;
            }
            it.log.push(Said {
                role: Role::User,
                call: None,
                text: words.text.clone(),
                status: None,
            });
            it.rows.push(Row {
                text: words.text,
                call: None,
            });
            return self.asks(session);
        }
    }

    fn ends(&mut self, session: &str) {
        let done = self.has(Planted::CrashIsDone);
        if let Some(it) = self.sessions.get_mut(session) {
            it.live = false;
            if let Some((_, row)) = it.runs.take()
                && let Some(row) = it.rows.get_mut(row)
            {
                row.call = Some(match done {
                    true => CallStatus::Done,
                    false => CallStatus::Uncertain,
                });
                it.log.push(Said {
                    role: Role::Tool,
                    call: None,
                    text: "It may have been done.".into(),
                    status: Some(CallStatus::Uncertain),
                });
            }
        }
    }

    fn names(&self) -> Vec<String> {
        self.sessions.keys().cloned().collect()
    }
}

impl Crossing for Pretend {
    fn start(&mut self, _: Who, id: &str, agent: &AgentRef) -> Started {
        match self.reaches() {
            true => Started::Ready {
                session: self.make(id, agent),
            },
            false => Started::Lost,
        }
    }

    fn start_cut(&mut self, _: Who, id: &str, agent: &AgentRef) -> Started {
        self.make(id, agent);
        self.kill_daemon();
        Started::Lost
    }

    fn sessions(&mut self, _: Who) -> Option<Vec<String>> {
        self.reaches().then(|| self.names())
    }

    fn submit(&mut self, _: Who, session: &str, id: &str, text: &str, _: bool) -> Reply {
        match self.reaches() {
            true => self.take(session, id, text),
            false => Reply::Lost,
        }
    }

    fn submit_cut(&mut self, _: Who, session: &str, id: &str, text: &str) -> Reply {
        self.take(session, id, text);
        self.kill_daemon();
        Reply::Lost
    }

    fn rows(&mut self, _: Who, session: &str) -> Option<Vec<Row>> {
        let stale = self.has(Planted::StaleFrame);
        let it = self.sessions.get(session).filter(|_| self.reaches())?;
        let mut rows = it.rows.clone();
        if !it.live || it.still && !stale {
            return None;
        }
        let waits = it.waits.iter();
        let waits = waits.filter(|words| stale || words.pairing == self.pairing);
        rows.extend(waits.map(|words| Row {
            text: words.text.clone(),
            call: None,
        }));
        if self.has(Planted::ForeignRow) {
            let mut others = self.sessions.iter().filter(|(name, _)| *name != session);
            rows.extend(
                others
                    .next()
                    .and_then(|(_, other)| other.rows.last().cloned()),
            );
        }
        Some(rows)
    }

    fn owners(&mut self) -> Vec<Owner> {
        let live = self.sessions.iter().filter(|(_, it)| it.live);
        let live = live.map(|(session, it)| Owner {
            session: session.clone(),
            incarnation: format!("run {}", it.pid),
            pid: it.pid,
        });
        live.chain(self.extra.iter().cloned()).collect()
    }

    fn kill_daemon(&mut self) {
        self.daemon = false;
        self.deaths += 1;
    }

    fn start_daemon(&mut self) {
        self.daemon = true;
        if self.has(Planted::OwnersDieWithDaemon) {
            for session in self.names() {
                let pid = self.pid();
                if let Some(it) = self.sessions.get_mut(&session) {
                    it.pid = pid;
                }
            }
        }
    }

    fn update_launcher(&mut self) {}

    fn kill_owner(&mut self, session: &str) {
        self.ends(session);
    }

    fn pause(&mut self, session: &str, still: bool) {
        if let Some(it) = self.sessions.get_mut(session) {
            it.still = still;
        }
    }

    fn stop(&mut self, session: &str) {
        self.ends(session);
    }

    fn resume(&mut self, _: Who, session: &str) -> Started {
        let (reaches, pid) = (self.reaches(), self.pid());
        match self.sessions.get_mut(session).filter(|_| reaches) {
            Some(it) => {
                (it.live, it.pid) = (true, pid);
                Started::Ready {
                    session: session.to_owned(),
                }
            }
            None => Started::Lost,
        }
    }

    fn unpair(&mut self, dies: bool) -> Cleanup {
        self.paired = false;
        if self.has(Planted::FalseCleanup) {
            return Cleanup::Done;
        }
        if dies {
            self.kill_daemon();
            return Cleanup::Lost;
        }
        Cleanup::Outstanding
    }

    fn pair(&mut self) {
        self.paired = true;
        self.pairing += 1;
    }

    fn rest(&mut self) {
        for session in self.names() {
            self.goes_on(&session);
        }
    }
}
