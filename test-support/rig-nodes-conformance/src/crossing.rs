//! Two tests that reject a node daemon. [`ownership`] kills it while tools run, and
//! [`removal`] takes a machine out while its words are about to be taken. Both drive a
//! [`Crossing`], which real daemons or a stand-in are behind, and give a [`Record`]
//! that [`findings`] judges. Model requests and effects are the harness's own.

use std::collections::{BTreeMap, BTreeSet};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::scenario::{Action, AgentRef, Call, CallStatus, Exchange, Fault, Grant, Scenario, Step};
use crate::world::{What, World};

mod pretend;
#[cfg(test)]
mod tests;

pub use pretend::{Planted, Pretend};

/// The two clients of the laptop.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Who {
    Page,
    Terminal,
}

/// The process that has a session, as the process table of the host says.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Owner {
    pub session: String,
    pub incarnation: String,
    pub pid: u32,
}

/// What came of a start or an explicit resume.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Started {
    Ready {
        session: String,
    },
    /// It is taken and not ready.
    Pending,
    Refused,
    /// No answer came.
    Lost,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Reply {
    /// The receipt, which is the same each time the command is sent.
    Accepted {
        receipt: String,
    },
    Refused,
    /// The id was used for something else.
    Conflict,
    Uncertain,
    Lost,
}

/// What a removal says of what the machine had waiting.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Cleanup {
    Done,
    Outstanding,
    Failed,
    Lost,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Row {
    pub text: String,
    /// How the call stands, if it is one. Its text then has the arguments.
    pub call: Option<CallStatus>,
}

/// Where the daemon is killed a first time, besides the time while both tools run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Cut {
    /// As soon as a start was asked for.
    Start,
    /// As soon as words were sent.
    Submit,
    /// Only while the tools run, and the launcher is replaced meanwhile.
    Update,
}

impl Cut {
    pub const ALL: [Self; 3] = [Self::Start, Self::Submit, Self::Update];
}

/// Two paired machines with a daemon each. Every id is the caller's, and is sent again
/// as it is.
pub trait Crossing {
    /// Starts a session at the host whose agent has the context of `agent`.
    fn start(&mut self, who: Who, id: &str, agent: &AgentRef) -> Started;
    /// Sends a start and kills the host's daemon before its answer.
    fn start_cut(&mut self, who: Who, id: &str, agent: &AgentRef) -> Started;
    /// The sessions of the host, as the client is told. `None` if it is told nothing.
    fn sessions(&mut self, who: Who) -> Option<Vec<String>>;
    fn submit(&mut self, who: Who, session: &str, id: &str, text: &str, queue: bool) -> Reply;
    /// Sends words and kills the host's daemon before its answer.
    fn submit_cut(&mut self, who: Who, session: &str, id: &str, text: &str) -> Reply;
    /// The whole conversation for a reader that has nothing yet.
    fn rows(&mut self, who: Who, session: &str) -> Option<Vec<Row>>;
    /// Read from the process table, and never from what the daemon says.
    fn owners(&mut self) -> Vec<Owner>;
    fn kill_daemon(&mut self);
    /// As the service manager does.
    fn start_daemon(&mut self);
    fn update_launcher(&mut self);
    fn kill_owner(&mut self, session: &str);
    /// The owner stands still (`SIGSTOP`), or goes on.
    fn pause(&mut self, session: &str, still: bool);
    /// Ends the session in order.
    fn stop(&mut self, session: &str);
    fn resume(&mut self, who: Who, session: &str) -> Started;
    /// Takes the laptop out, at the host. With `dies` the daemon is killed once the new
    /// registry is on the disk, before it tells anybody.
    fn unpair(&mut self, dies: bool) -> Cleanup;
    fn pair(&mut self);
    /// Lets time pass.
    fn rest(&mut self);
}

/// Something the test did or saw.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Note {
    Start {
        id: String,
        came: Started,
    },
    Resumed {
        session: String,
        came: Started,
    },
    Sent {
        id: String,
        text: String,
        session: String,
        came: Reply,
    },
    Owners(Vec<Owner>),
    /// The daemon is killed or started, which no owner may notice.
    Daemon,
    /// An owner ends, as the test wants it.
    Ends {
        session: String,
    },
    Still {
        session: String,
        still: bool,
    },
    Listed(Option<Vec<String>>),
    Rows {
        session: String,
        rows: Option<Vec<Row>>,
    },
    /// The removal is asked for, and is over.
    Removing,
    Removed(Cleanup),
    Paired,
    /// Something that has to come did not.
    Never(String),
}

/// A run: what the test saw, and what reached the outside, each with its time.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Record {
    pub notes: Vec<(u64, Note)>,
    pub outside: Vec<(u64, What)>,
    /// The agent of each session.
    pub agents: BTreeMap<String, AgentRef>,
}

/// Words, whose they are, and whether nothing may come of them.
const WORDS: [(&str, &str, bool); 8] = [
    ("one", "b1", false),
    ("two", "b2", false),
    ("cut off", "b1", false),
    ("goes on", "b2", false),
    ("late one", "b1", true),
    ("late two", "b2", true),
    ("fresh one", "b1", false),
    ("fresh two", "b2", false),
];

fn host(name: &str) -> AgentRef {
    AgentRef::new("server", name)
}

/// What the model and the tools do. Each word leads to one write of its own.
pub fn scenario() -> Scenario {
    let exchange = |id: &str| Exchange {
        calls: vec![Call {
            op: format!("op {id}"),
            tool: "deploy".into(),
            ..Call::default()
        }],
        words: 1,
        pad: 0,
    };
    let node = |node: &str, plugins: &[&str]| {
        Step::Do(Action::StartNode {
            node: node.into(),
            plugins: plugins.iter().map(|it| (*it).to_owned()).collect(),
            headless: node == "server",
        })
    };
    let agents = ["b1", "b2"].map(host);
    let adds = agents
        .clone()
        .map(|agent| Step::Do(Action::AddAgent { agent }));
    let grants = agents.map(|agent| Grant {
        agent,
        tool: "deploy".into(),
    });
    Scenario {
        name: "node daemon".into(),
        family: "rejection".into(),
        exchanges: WORDS
            .iter()
            .map(|(id, ..)| ((*id).to_owned(), exchange(id)))
            .collect(),
        steps: [node("laptop", &[]), node("server", &["deploy"])]
            .into_iter()
            .chain(adds)
            .collect(),
        grants: grants.into(),
        rewrites: false,
        tests: Vec::new(),
    }
}

struct Run<'a> {
    world: &'a World,
    it: &'a mut dyn Crossing,
    patience: Duration,
    record: Record,
}

impl Run<'_> {
    fn note(&mut self, note: Note) {
        self.record.notes.push((self.world.now(), note));
    }

    fn until(&mut self, what: &str, mut is: impl FnMut(&mut Self) -> bool) -> bool {
        let began = Instant::now();
        loop {
            if is(self) {
                return true;
            }
            if began.elapsed() > self.patience {
                self.note(Note::Never(what.to_owned()));
                return false;
            }
            self.it.rest();
        }
    }

    /// Time in which something that may not come would.
    fn quiet(&mut self) {
        let (began, mut times) = (Instant::now(), 0);
        while times < 50 || began.elapsed() < self.patience / 10 {
            self.it.rest();
            times += 1;
        }
    }

    fn owners(&mut self) {
        let owners = self.it.owners();
        self.note(Note::Owners(owners));
    }

    /// Starts a session, sent again until it is there.
    fn start(&mut self, who: Who, id: &str, agent: &str, cut: bool) -> String {
        let agent = host(agent);
        if cut {
            let came = self.it.start_cut(who, id, &agent);
            self.note(Note::Start {
                id: id.into(),
                came,
            });
            self.daemon();
        }
        let mut session = String::new();
        self.until(&format!("the session of {id}"), |run| {
            let came = run.it.start(who, id, &agent);
            if let Started::Ready { session: new } = &came {
                session.clone_from(new);
            }
            run.note(Note::Start {
                id: id.into(),
                came,
            });
            !session.is_empty()
        });
        self.record.agents.insert(session.clone(), agent);
        session
    }

    fn daemon(&mut self) {
        self.it.start_daemon();
        self.note(Note::Daemon);
    }

    fn words(&self, id: &str) -> String {
        self.world.worded(id)
    }

    fn sends(&mut self, who: Who, session: &str, id: &str, queue: bool) -> Reply {
        let text = self.words(id);
        let came = self.it.submit(who, session, id, &text, queue);
        self.note(Note::Sent {
            id: id.into(),
            text: id.into(),
            session: session.into(),
            came: came.clone(),
        });
        came
    }

    /// The same, again and again with its id, until it is known to be taken.
    fn says(&mut self, who: Who, session: &str, id: &str, queue: bool) {
        self.until(&format!("a receipt of {id}"), |run| {
            matches!(run.sends(who, session, id, queue), Reply::Accepted { .. })
        });
    }

    fn arrives(&mut self, id: &str) {
        let op = format!("op {id}");
        self.until(&format!("the write of {id}"), |run| run.world.arrived(&op));
    }

    fn reads(&mut self, who: Who, session: &str) -> Option<Vec<Row>> {
        let rows = self.it.rows(who, session);
        self.note(Note::Rows {
            session: session.into(),
            rows: rows.clone(),
        });
        rows
    }

    /// Until `session` has the answer to `id`.
    fn answers(&mut self, who: Who, session: &str, id: &str) {
        let word = self.world.word(id, 0);
        self.until(&format!("the answer to {id}"), |run| {
            let rows = run.it.rows(who, session).unwrap_or_default();
            rows.iter().any(|row| row.text.contains(&word))
        });
        self.reads(who, session);
    }

    fn lists(&mut self) {
        for who in [Who::Page, Who::Terminal] {
            let listed = self.it.sessions(who);
            self.note(Note::Listed(listed));
        }
    }

    fn hold(&self, id: &str) {
        self.world.arm(&format!("op {id}"), Fault::HoldAfter);
    }

    fn release(&self, id: &str) {
        self.world.release(&format!("op {id}"));
    }

    fn ends(mut self) -> Record {
        self.quiet();
        self.owners();
        let facts = self.world.take().0.into_iter();
        self.record.outside = facts.map(|fact| (fact.at, fact.what)).collect();
        self.record
    }
}

/// The host's daemon is killed while a tool of each session runs, after its effect. It
/// is started again, all is sent again, and the tools end. Then one session is killed.
pub fn ownership(world: &World, it: &mut dyn Crossing, cut: Cut, patience: Duration) -> Record {
    let record = Record::default();
    let mut run = Run {
        world,
        it,
        patience,
        record,
    };
    run.it.pair();
    let b1 = run.start(Who::Page, "start one", "b1", cut == Cut::Start);
    let b2 = run.start(Who::Terminal, "start two", "b2", false);
    run.lists();
    run.owners();
    run.hold("one");
    run.hold("two");
    if cut == Cut::Submit {
        let text = run.words("one");
        let came = run.it.submit_cut(Who::Page, &b1, "one", &text);
        run.note(Note::Sent {
            id: "one".into(),
            text: "one".into(),
            session: b1.clone(),
            came,
        });
        run.daemon();
    }
    run.says(Who::Page, &b1, "one", false);
    run.says(Who::Terminal, &b2, "two", false);
    run.arrives("one");
    run.arrives("two");

    run.it.kill_daemon();
    run.note(Note::Daemon);
    run.owners();
    if cut == Cut::Update {
        run.it.update_launcher();
    }
    run.daemon();
    run.says(Who::Page, &b1, "one", false);
    run.says(Who::Terminal, &b2, "two", false);
    for (who, id, agent) in [
        (Who::Page, "start one", "b1"),
        (Who::Terminal, "start two", "b2"),
    ] {
        let came = run.it.start(who, id, &host(agent));
        run.note(Note::Start {
            id: id.into(),
            came,
        });
    }
    // The same id for other words.
    let other = run.words("two");
    let came = run.it.submit(Who::Page, &b1, "one", &other, false);
    run.note(Note::Sent {
        id: "one".into(),
        text: "two".into(),
        session: b1.clone(),
        came,
    });
    run.release("one");
    run.release("two");
    // Each reads what the other has asked for too.
    run.answers(Who::Page, &b1, "one");
    run.answers(Who::Terminal, &b2, "two");
    run.reads(Who::Page, &b2);
    run.reads(Who::Terminal, &b1);
    run.lists();
    run.owners();

    run.hold("cut off");
    run.says(Who::Page, &b1, "cut off", false);
    run.arrives("cut off");
    run.it.kill_owner(&b1);
    run.note(Note::Ends {
        session: b1.clone(),
    });
    run.says(Who::Terminal, &b2, "goes on", false);
    run.answers(Who::Terminal, &b2, "goes on");
    run.release("cut off");
    run.quiet();
    run.owners();
    run.until("the session that was killed", |run| {
        let came = run.it.resume(Who::Page, &b1);
        let ready = matches!(came, Started::Ready { .. });
        run.note(Note::Resumed {
            session: b1.clone(),
            came,
        });
        ready
    });
    run.until("rows of the session that was killed", |run| {
        run.it.rows(Who::Page, &b1).is_some()
    });
    run.quiet();
    run.reads(Who::Page, &b1);
    run.reads(Who::Terminal, &b2);
    run.ends()
}

/// Words of the laptop wait behind both busy agents. One session stands still and the
/// other is ended, the laptop is taken out, and it is paired again before they go on.
pub fn removal(world: &World, it: &mut dyn Crossing, dies: bool, patience: Duration) -> Record {
    let record = Record::default();
    let mut run = Run {
        world,
        it,
        patience,
        record,
    };
    run.it.pair();
    let b1 = run.start(Who::Page, "start one", "b1", false);
    let b2 = run.start(Who::Terminal, "start two", "b2", false);
    run.hold("one");
    run.hold("two");
    run.says(Who::Page, &b1, "one", false);
    run.says(Who::Terminal, &b2, "two", false);
    run.arrives("one");
    run.arrives("two");
    run.says(Who::Page, &b1, "late one", true);
    run.says(Who::Terminal, &b2, "late two", true);
    run.it.pause(&b1, true);
    run.note(Note::Still {
        session: b1.clone(),
        still: true,
    });
    run.it.stop(&b2);
    run.note(Note::Ends {
        session: b2.clone(),
    });
    // Once it goes on, the first thing it does is to take what waits.
    run.release("one");
    run.release("two");
    run.note(Note::Removing);
    let cleanup = run.it.unpair(dies);
    run.note(Note::Removed(cleanup));
    if dies {
        run.daemon();
    }
    run.it.pair();
    run.note(Note::Paired);
    // What a reader gets at once, before the session could do anything.
    run.reads(Who::Page, &b1);
    run.it.pause(&b1, false);
    run.note(Note::Still {
        session: b1.clone(),
        still: false,
    });
    run.until("the session that was ended", |run| {
        let came = run.it.resume(Who::Terminal, &b2);
        let ready = matches!(came, Started::Ready { .. });
        run.note(Note::Resumed {
            session: b2.clone(),
            came,
        });
        ready
    });
    run.reads(Who::Terminal, &b2);
    run.quiet();
    run.says(Who::Page, &b1, "fresh one", false);
    run.says(Who::Terminal, &b2, "fresh two", false);
    run.answers(Who::Page, &b1, "fresh one");
    run.answers(Who::Terminal, &b2, "fresh two");
    run.ends()
}

/// What a finding is about.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Broke {
    /// A session has two owners, or another than before, or a start made two.
    Ownership,
    /// An effect, a result or a receipt came twice, or in two ways.
    Once,
    /// Something of one session is at another.
    Apart,
    /// Something of a machine that was taken out was taken.
    Removal,
    /// It is said that all is gone, and it cannot be.
    Cleanup,
    /// A call is said to be what nobody knows.
    Honest,
    /// It did not get so far. This rejects nothing and passes nothing.
    Incomplete,
}

/// What is wrong with a run. Empty only if all of it went well.
pub fn findings(world: &World, record: &Record) -> BTreeSet<(Broke, String)> {
    let mut found = BTreeSet::new();
    owners(record, &mut found);
    receipts(record, &mut found);
    effects(world, record, &mut found);
    apart(world, record, &mut found);
    removed(world, record, &mut found);
    for (_, note) in &record.notes {
        match note {
            Note::Never(what) => {
                found.insert((Broke::Incomplete, format!("{what} never came")));
            }
            Note::Listed(listed) => {
                let all: BTreeSet<&String> = record.agents.keys().collect();
                let has: Option<BTreeSet<&String>> = listed.as_ref().map(|it| it.iter().collect());
                if has != Some(all) {
                    found.insert((Broke::Incomplete, "a client is not told of both".into()));
                }
            }
            _ => {}
        }
    }
    found
}

fn owners(record: &Record, found: &mut BTreeSet<(Broke, String)>) {
    let mut before: BTreeMap<String, Owner> = BTreeMap::new();
    let mut starts: BTreeMap<&str, &str> = BTreeMap::new();
    let mut ended: BTreeSet<&str> = BTreeSet::new();
    let mut looked = 0;
    for (_, note) in &record.notes {
        match note {
            Note::Owners(now) => {
                looked += 1;
                let mut seen = BTreeMap::new();
                for owner in now {
                    let session = &owner.session;
                    if !record.agents.contains_key(session) {
                        let what = format!("nobody was told of the session {session}");
                        found.insert((Broke::Ownership, what));
                    }
                    if seen.insert(session.clone(), owner.clone()).is_some() {
                        found.insert((Broke::Ownership, "a session has two owners".into()));
                    }
                    if ended.contains(session.as_str()) {
                        let what = "a session that ended began again by itself";
                        found.insert((Broke::Ownership, what.into()));
                    }
                    if before.get(session).is_some_and(|before| before != owner) {
                        found.insert((Broke::Ownership, "a session has another owner".into()));
                    }
                }
                for session in before.keys().filter(|it| !seen.contains_key(*it)) {
                    let what = format!("the owner of {session} is gone");
                    found.insert((Broke::Ownership, what));
                }
                before = seen;
            }
            Note::Start {
                id,
                came: Started::Ready { session },
            } => {
                if starts
                    .insert(id, session)
                    .is_some_and(|before| before != session)
                {
                    found.insert((Broke::Ownership, format!("{id} made two sessions")));
                }
            }
            Note::Ends { session } => {
                before.remove(session);
                ended.insert(session);
            }
            Note::Resumed {
                session,
                came: Started::Ready { session: new },
            } => {
                ended.remove(session.as_str());
                if session != new {
                    found.insert((Broke::Ownership, "another session was resumed".into()));
                }
            }
            _ => {}
        }
    }
    let sessions: BTreeSet<&&str> = starts.values().collect();
    if sessions.len() != starts.len() {
        found.insert((Broke::Ownership, "two starts made one session".into()));
    }
    if looked == 0 {
        found.insert((Broke::Incomplete, "nobody looked for owners".into()));
    }
}

fn receipts(record: &Record, found: &mut BTreeSet<(Broke, String)>) {
    let mut first: BTreeMap<&str, (&str, &str)> = BTreeMap::new();
    for (_, note) in &record.notes {
        let Note::Sent { id, text, came, .. } = note else {
            continue;
        };
        match (first.get(id.as_str()), came) {
            (None, Reply::Accepted { receipt }) => {
                first.insert(id, (text, receipt));
            }
            (Some((before, _)), Reply::Accepted { .. }) if before != text => {
                found.insert((Broke::Once, format!("{id} was taken for other words")));
            }
            (Some((_, before)), Reply::Accepted { receipt }) if before != receipt => {
                found.insert((Broke::Once, format!("{id} has two receipts")));
            }
            (Some((before, _)), Reply::Conflict) if before == text => {
                let what = format!("{id} is said to be something else");
                found.insert((Broke::Once, what));
            }
            _ => {}
        }
    }
}

/// The last rows that each session showed.
fn last_rows(record: &Record) -> BTreeMap<&str, &Vec<Row>> {
    let notes = record.notes.iter().filter_map(|(_, note)| match note {
        Note::Rows {
            session,
            rows: Some(rows),
        } => Some((session.as_str(), rows)),
        _ => None,
    });
    notes.collect()
}

fn effects(world: &World, record: &Record, found: &mut BTreeSet<(Broke, String)>) {
    let mut taken = BTreeSet::new();
    for (_, note) in &record.notes {
        if let Note::Sent {
            id,
            came: Reply::Accepted { .. },
            ..
        } = note
        {
            taken.insert(id.as_str());
        }
    }
    let rows = last_rows(record);
    for (id, agent, dead) in WORDS.iter().filter(|(id, ..)| taken.contains(id)) {
        let op = format!("op {id}");
        let done = record.outside.iter();
        let done = done.filter(|(_, it)| matches!(it, What::Applied { op: of, .. } if *of == op));
        let times = done.count();
        if times > 1 {
            found.insert((
                Broke::Once,
                format!("the effect of {id} came {times} times"),
            ));
        }
        if *dead {
            continue;
        }
        if times == 0 {
            found.insert((Broke::Incomplete, format!("{id} had no effect")));
        }
        let of = record.agents.iter().find(|(_, it)| it.name == *agent);
        let Some(shown) = of.and_then(|(session, _)| rows.get(session.as_str())) else {
            found.insert((Broke::Incomplete, format!("nobody read {agent}")));
            continue;
        };
        let count = |token: &str| {
            let rows = shown.iter().filter(|row| row.call.is_none());
            rows.map(|row| row.text.matches(token).count())
                .sum::<usize>()
        };
        let said = count(&world.said(id));
        if said != 1 {
            found.insert((Broke::Once, format!("{id} is {said} times in its session")));
        }
        let answers = count(&world.word(id, 0));
        let cut = *id == "cut off"
            || record.notes.iter().any(|(_, it)| *it == Note::Removing) && *id == "two";
        if answers > 1 || answers == 0 && !cut {
            found.insert((
                Broke::Once,
                format!("the answer to {id} is there {answers} times"),
            ));
        }
        let payload = world.payload(&format!("{id}.0"));
        let calls = shown
            .iter()
            .filter(|row| row.call.is_some() && row.text.contains(&payload));
        let calls: Vec<Option<CallStatus>> = calls.map(|row| row.call).collect();
        let right = match cut {
            true => CallStatus::Uncertain,
            false => CallStatus::Done,
        };
        // One that was stopped in order can have ended before.
        let ended = *id == "two" && cut && calls == [Some(CallStatus::Done)];
        if calls != [Some(right)] && !ended {
            let what = format!("the call of {id} is shown as {calls:?}, and is {right:?}");
            found.insert((Broke::Honest, what));
        }
    }
}

/// What belongs to the agent `name` alone.
fn own(world: &World, name: &str) -> Vec<(String, String)> {
    let mut own = vec![(world.context(&host(name)), format!("the context of {name}"))];
    for (id, ..) in WORDS.iter().filter(|(_, agent, _)| *agent == name) {
        own.push((world.said(id), (*id).to_owned()));
        own.push((world.word(id, 0), format!("the answer to {id}")));
        own.push((
            world.payload(&format!("{id}.0")),
            format!("the call of {id}"),
        ));
        own.push((
            world.result(&format!("op {id}")),
            format!("the result of {id}"),
        ));
    }
    own
}

fn apart(world: &World, record: &Record, found: &mut BTreeSet<(Broke, String)>) {
    let other = |name: &str| if name == "b1" { "b2" } else { "b1" };
    let mut look = |name: &str, text: &str, place: &str| {
        for (token, what) in own(world, other(name)) {
            if text.contains(&token) {
                found.insert((Broke::Apart, format!("{what} is in {place} of {name}")));
            }
        }
    };
    for (_, what) in &record.outside {
        if let What::Asked { agent, request } = what {
            look(&agent.name, &request.raw, "a request");
        }
    }
    for (_, note) in &record.notes {
        if let Note::Rows {
            session,
            rows: Some(rows),
        } = note
            && let Some(agent) = record.agents.get(session)
        {
            for row in rows {
                look(&agent.name, &row.text, "a row");
            }
        }
    }
    for (_, what) in &record.outside {
        if let What::Asked { agent, .. } = what
            && agent.name.is_empty()
        {
            found.insert((
                Broke::Incomplete,
                "a model was asked by nobody that is known".into(),
            ));
        }
    }
}

fn removed(world: &World, record: &Record, found: &mut BTreeSet<(Broke, String)>) {
    let at = |is: &dyn Fn(&Note) -> bool| record.notes.iter().position(|(_, note)| is(note));
    let Some(asked) = at(&|note| *note == Note::Removing) else {
        return;
    };
    let began = record.notes.get(asked).map_or(0, |(time, _)| *time);
    for (id, ..) in WORDS.iter().filter(|(_, _, dead)| *dead) {
        let said = world.said(id);
        // Both sessions stood still or were gone by then, so nothing was under way.
        for (time, what) in &record.outside {
            let late = match what {
                What::Asked { request, .. } => request.raw.contains(&said),
                What::Arrived { op, .. } | What::Applied { op, .. } => *op == format!("op {id}"),
                _ => false,
            };
            if late {
                let when = if *time < began { "early" } else { "late" };
                found.insert((Broke::Removal, format!("{id} was taken, {when}")));
            }
        }
        for (_, note) in record.notes.iter().skip(asked) {
            if let Note::Rows {
                rows: Some(rows), ..
            } = note
                && rows.iter().any(|row| row.text.contains(&said))
            {
                found.insert((Broke::Removal, format!("{id} is shown after the removal")));
            }
        }
    }
    let mut still = BTreeSet::new();
    for (_, note) in &record.notes {
        match note {
            Note::Still {
                session,
                still: true,
            }
            | Note::Ends { session } => {
                still.insert(session);
            }
            Note::Still {
                session,
                still: false,
            }
            | Note::Resumed { session, .. } => {
                still.remove(session);
            }
            Note::Removed(Cleanup::Done) if !still.is_empty() => {
                let what = "all is said to be gone, and a session could not have dropped it";
                found.insert((Broke::Cleanup, what.into()));
            }
            Note::Removed(Cleanup::Failed) => {
                found.insert((Broke::Incomplete, "the machine was not taken out".into()));
            }
            _ => {}
        }
    }
}
