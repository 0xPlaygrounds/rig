//! Machines that answer by chance, late, twice, or with what no machine should say.
//! What the page is told bit by bit has to be what it is told at once.

use std::collections::{BTreeMap, BTreeSet};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::time::{Duration, Instant};

use super::*;
use crate::RowKind;

struct Dice(u64);

impl Dice {
    fn new(seed: u64, turn: u64) -> Self {
        Self(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ turn.rotate_left(32))
    }

    fn below(&mut self, end: usize) -> usize {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut it = self.0;
        it = (it ^ (it >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        it = (it ^ (it >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        usize::try_from((it ^ (it >> 31)) % (end.max(1) as u64)).unwrap_or_default()
    }

    fn one_in(&mut self, of: usize) -> bool {
        self.below(of) == 0
    }

    fn pick<T: Clone>(&mut self, of: &[T]) -> Option<T> {
        of.get(self.below(of.len())).cloned()
    }
}

/// An agent as its machine has it.
#[derive(Clone)]
struct Real {
    id: String,
    rows: Vec<Row>,
    at: u64,
    changes: Vec<(u64, usize)>,
    turn: Option<u64>,
    /// The messages it took.
    took: BTreeSet<String>,
}

/// A machine, by its pairing.
#[derive(Clone)]
struct Machine2 {
    node: String,
    run: String,
    session: String,
    agents: Vec<Real>,
}

/// What a page has after all it was told.
#[derive(Default)]
struct Client {
    target: Option<String>,
    first: usize,
    rows: Vec<Row>,
    pending: Vec<Message>,
}

impl Client {
    fn hear(&mut self, tell: Tell) -> Result<(), String> {
        match tell {
            Tell::Chat {
                target,
                first,
                rows,
                pending,
                ..
            } => {
                (self.target, self.first, self.rows, self.pending) = (target, first, rows, pending)
            }
            Tell::Rows { at, rows, .. } => {
                if at > self.rows.len() {
                    return Err(format!("FAULT: rows from {at} on, of {}", self.rows.len()));
                }
                self.rows.truncate(at);
                self.rows.extend(rows);
            }
            Tell::Older {
                target,
                first,
                mut rows,
            } if Some(&target) == self.target.as_ref() => {
                rows.append(&mut self.rows);
                (self.first, self.rows) = (first, rows);
            }
            Tell::Pending { pending, .. } => self.pending = pending,
            _ => {}
        }
        Ok(())
    }
}

/// A message as it was typed, and what is known of it.
#[derive(Clone, Debug)]
struct Typed {
    key: String,
    text: String,
    dismissed: bool,
    /// A machine said for good what came of it.
    over: bool,
}

#[derive(Default)]
struct Trial {
    page: Page,
    client: Client,
    machines: Vec<Machine2>,
    /// The pairings that are over.
    gone: BTreeSet<String>,
    asked: Vec<Request>,
    typed: BTreeMap<String, Typed>,
    drafts: BTreeMap<String, String>,
    count: u64,
    log: Vec<String>,
    tally: BTreeMap<&'static str, usize>,
}

impl Trial {
    fn named(&mut self, what: &str) -> String {
        self.count += 1;
        format!("{what}{}", self.count)
    }

    fn row(&mut self, node: &str, dice: &mut Dice) -> Row {
        let id = self.named("row");
        let kinds = [
            RowKind::User,
            RowKind::Agent,
            RowKind::Notice,
            RowKind::Waiting,
            RowKind::Kept,
        ];
        Row {
            text: format!("read of <{node}> {id}"),
            id,
            kind: dice.pick(&kinds).unwrap_or(RowKind::User),
            by: None,
            call: None,
            cut: dice.one_in(6),
            sent: None,
        }
    }

    fn pair(&mut self, dice: &mut Dice) {
        let node = self.named("pairing");
        let mut agents = Vec::new();
        for _ in 0..1 + dice.below(3) {
            let id = self.named("agent");
            let rows = (0..dice.below(12)).map(|_| self.row(&node, dice)).collect();
            agents.push(Real {
                id,
                rows,
                at: 1,
                changes: Vec::new(),
                turn: None,
                took: BTreeSet::new(),
            });
        }
        let run = self.named("run");
        let session = self.named("session");
        self.machines.push(Machine2 {
            node,
            run,
            session,
            agents,
        });
        self.know();
    }

    fn know(&mut self) {
        let known = self.machines.iter();
        let known = known.map(|it| (it.node.clone(), format!("name of {}", it.node)));
        self.page.machines(known.collect());
    }

    /// The keys of the agents there are, and of some that are none.
    fn keys(&self) -> Vec<String> {
        let all = self.machines.iter().flat_map(|machine| {
            let target = |agent: &Real| Target {
                node: machine.node.clone(),
                session: machine.session.clone(),
                agent: agent.id.clone(),
            };
            machine.agents.iter().map(move |agent| key(&target(agent)))
        });
        all.chain(self.typed.values().map(|typed| typed.key.clone()))
            .collect()
    }

    /// What an honest machine says to `asked`, and does.
    fn honest(&mut self, asked: &Request, dice: &mut Dice) -> Option<Reply> {
        let machine = self
            .machines
            .iter_mut()
            .find(|it| it.node == asked.target.node)?;
        if asked.op == Op::List {
            let agents = machine.agents.iter().map(|agent| AgentRow {
                agent: agent.id.clone(),
                title: agent.id.clone(),
                state: AgentState::Done,
                kept: false,
                tool: None,
            });
            return Some(Reply::Agents {
                session: machine.session.clone(),
                agents: agents.collect(),
            });
        }
        let run = machine.run.clone();
        let here = machine.session == asked.target.session;
        let agent = machine
            .agents
            .iter_mut()
            .find(|it| here && it.id == asked.target.agent);
        let Some(agent) = agent else {
            return Some(Reply::Rejected(Reject::Missing));
        };
        let through = Cursor {
            run: run.clone(),
            at: agent.at,
        };
        let turn = agent.turn;
        let window = 4;
        let stands = |at: &Cursor| at.run == run && at.at == through.at;
        Some(match &asked.op {
            Op::Read { after: Some(after) } if after.run == run => {
                let changes = agent.changes.iter().filter(|(at, _)| *at > after.at);
                let at = changes
                    .map(|(_, row)| *row)
                    .min()
                    .unwrap_or(agent.rows.len());
                let at = at.min(agent.rows.len());
                let rows = agent.rows.get(at..).unwrap_or_default().to_vec();
                Reply::Delta {
                    through,
                    turn,
                    at,
                    rows,
                }
            }
            Op::Read { .. } => {
                let first = agent.rows.len().saturating_sub(window);
                let rows = agent.rows.get(first..).unwrap_or_default().to_vec();
                Reply::Snapshot {
                    through,
                    turn,
                    first,
                    rows,
                }
            }
            Op::Older { at, before } if stands(at) && *before <= agent.rows.len() => {
                let first = before.saturating_sub(window);
                let rows = agent.rows.get(first..*before).unwrap_or_default().to_vec();
                Reply::Older { first, rows }
            }
            Op::Whole { row, from, .. } => {
                let row = agent.rows.iter().find(|it| it.id == *row);
                let row = row
                    .and_then(|row| serde_json::to_string(row).ok())
                    .unwrap_or_default();
                let rest = row.get(*from..).unwrap_or_default();
                let (text, more) = rest.split_at(rest.len().min(1 + dice.below(80)));
                Reply::Part {
                    text: text.to_owned(),
                    more: !more.is_empty(),
                }
            }
            Op::Submit { id, text, .. } => {
                if agent.took.insert(id.clone()) {
                    let from = agent.rows.len();
                    agent.rows.push(Row {
                        id: format!("row of {id}"),
                        kind: RowKind::User,
                        text: text.clone(),
                        by: None,
                        call: None,
                        cut: false,
                        sent: Some(id.clone()),
                    });
                    agent.at += 1;
                    agent.changes.push((agent.at, from));
                }
                let at = agent.at;
                Reply::Accepted {
                    through: Cursor { run, at },
                }
            }
            Op::Cancel { .. } => Reply::Accepted { through },
            Op::Older { .. } | Op::List => Reply::Rejected(Reject::Stale),
        })
    }

    /// What no machine should say. It did nothing then.
    fn strange(&mut self, asked: &Request, dice: &mut Dice) -> Option<Reply> {
        let sizes = [0, 1, 2, 7, 1 << 40, usize::MAX - 1, usize::MAX];
        let node = asked.target.node.clone();
        let rows: Vec<Row> = (0..dice.below(5)).map(|_| self.row(&node, dice)).collect();
        let run = dice.pick(&["".to_owned(), self.machines.first()?.run.clone()])?;
        let at = dice.pick(&[0, 1, 5, u64::MAX])?;
        let (through, first) = (Cursor { run, at }, dice.pick(&sizes)?);
        let turn = dice.one_in(2).then_some(at);
        let reply = match dice.below(8) {
            0 | 1 => Reply::Snapshot {
                through,
                turn,
                first,
                rows,
            },
            2 => Reply::Delta {
                through,
                turn,
                at: first,
                rows,
            },
            3 => Reply::Older { first, rows },
            4 => Reply::Part {
                text: "{\"id\":".repeat(dice.below(4)),
                more: dice.one_in(2),
            },
            5 => {
                let agents = (0..dice.below(4)).map(|_| AgentRow {
                    agent: dice
                        .pick(&["", "same", "other"])
                        .unwrap_or_default()
                        .to_owned(),
                    title: "\u{202e}".repeat(dice.below(4)),
                    state: AgentState::Working,
                    kept: true,
                    tool: None,
                });
                Reply::Agents {
                    session: String::new(),
                    agents: agents.collect(),
                }
            }
            _ => {
                let all = [
                    Reject::Denied,
                    Reject::Conflict,
                    Reject::Stale,
                    Reject::Busy,
                    Reject::Missing,
                    Reject::Invalid,
                    Reject::Uncertain,
                    Reject::Unsaved,
                ];
                Reply::Rejected(dice.pick(&all)?)
            }
        };
        // As it comes off the link, with a letter changed at times.
        let mut bytes = serde_json::to_vec(&reply).ok()?;
        while dice.one_in(3) {
            let (at, byte) = (dice.below(bytes.len()), dice.below(256));
            *bytes.get_mut(at)? = u8::try_from(byte).ok()?;
        }
        serde_json::from_slice(&bytes).ok()
    }

    fn act(&mut self, dice: &mut Dice) {
        let Some(target) = dice.pick(&self.keys()) else {
            return;
        };
        let text = format!("typed{}", self.count);
        let id = self.named("message");
        let action = match dice.below(12) {
            0..=3 => Action::Show { target },
            4 | 5 => {
                self.drafts.insert(target.clone(), text.clone());
                let draft = Action::Draft {
                    target: target.clone(),
                    text,
                };
                if !self.page.act(draft, String::new()) {
                    self.drafts.remove(&target);
                }
                return;
            }
            6 | 7 => {
                let queue = dice.one_in(2);
                let prompt = Action::Prompt {
                    target: target.clone(),
                    text: text.clone(),
                    queue,
                    age: 0,
                };
                if self.page.act(prompt, id.clone()) {
                    self.drafts.remove(&target);
                    let typed = Typed {
                        key: target,
                        text,
                        dismissed: false,
                        over: false,
                    };
                    self.typed.insert(id, typed);
                }
                return;
            }
            8 => Action::Older { target },
            9 => {
                let ids: Vec<_> = self.client.rows.iter().map(|row| row.id.clone()).collect();
                let id = dice.pick(&ids).unwrap_or_default();
                Action::Whole { target, id }
            }
            10 => {
                let over = self
                    .client
                    .pending
                    .iter()
                    .filter(|it| it.state != Sending::Sending);
                let over: Vec<_> = over.map(|it| it.id.clone()).collect();
                let (Some(id), Some(target)) = (dice.pick(&over), self.client.target.clone())
                else {
                    return;
                };
                if let Some(typed) = self.typed.get_mut(&id) {
                    typed.dismissed = true;
                }
                Action::Dismiss { target, id }
            }
            _ => Action::Stop {
                target,
                turn: "run1 1".to_owned(),
            },
        };
        self.page.act(action, id);
    }

    /// Something happens at the machines.
    fn live(&mut self, dice: &mut Dice) {
        let at = dice.below(self.machines.len());
        let Some(mut machine) = self.machines.get(at).cloned() else {
            return self.pair(dice);
        };
        match dice.below(12) {
            0 => return self.pair(dice),
            1 => {
                self.machines.remove(at);
                self.gone.insert(machine.node);
                return self.know();
            }
            2 => machine.run = self.named("run"),
            3 if machine.agents.len() > 1 => {
                machine.agents.pop();
            }
            4 => {
                let id = self.named("agent");
                let rows = vec![self.row(&machine.node, dice)];
                machine.agents.push(Real {
                    id,
                    rows,
                    at: 1,
                    changes: Vec::new(),
                    turn: None,
                    took: BTreeSet::new(),
                });
            }
            _ => {
                let agent = dice.below(machine.agents.len());
                let more: Vec<_> = (0..dice.below(4))
                    .map(|_| self.row(&machine.node, dice))
                    .collect();
                if let Some(agent) = machine.agents.get_mut(agent) {
                    let from = match dice.one_in(4) {
                        true => dice.below(agent.rows.len() + 1),
                        false => agent.rows.len(),
                    };
                    agent.rows.truncate(from);
                    agent.rows.extend(more);
                    agent.at += 1;
                    agent.changes.push((agent.at, from));
                    agent.turn = dice.one_in(2).then_some(agent.at);
                }
            }
        }
        if let Some(it) = self.machines.get_mut(at) {
            *it = machine;
        }
    }

    fn answer(&mut self, hostile: bool, dice: &mut Dice) {
        if self.asked.is_empty() {
            return;
        }
        let at = dice.below(self.asked.len());
        let Some(asked) = self.asked.get(at).cloned() else {
            return;
        };
        // At times a read is answered twice. Of a command there is one answer.
        if !asked.op.reads() || !dice.one_in(20) {
            self.asked.remove(at);
        }
        let (what, reply) = match dice.below(20) {
            0 => ("unsent", Err(Lost::Unsent)),
            1 => {
                let _ = self.honest(&asked, dice);
                ("done and lost", Err(Lost::Unknown))
            }
            2 => ("lost", Err(Lost::Unknown)),
            3 | 4 => {
                let all = [Reject::Busy, Reject::Stale, Reject::Denied, Reject::Unsaved];
                let why = dice.pick(&all).unwrap_or(Reject::Busy);
                ("rejected", Ok(Reply::Rejected(why)))
            }
            5..=7 if hostile => match self.strange(&asked, dice) {
                Some(reply) => ("strange", Ok(reply)),
                None => return,
            },
            _ => match self.honest(&asked, dice) {
                Some(reply) => ("honest", Ok(reply)),
                None => ("no machine", Err(Lost::Unsent)),
            },
        };
        *self.tally.entry(what).or_default() += 1;
        if let (Op::Submit { id, .. }, Ok(reply)) = (&asked.op, &reply)
            && let Some(typed) = self.typed.get_mut(id)
            && !matches!(reply, Reply::Rejected(Reject::Busy))
        {
            typed.over = matches!(reply, Reply::Accepted { .. } | Reply::Rejected(_));
        }
        self.log.push(format!("{what} {asked:?} {reply:?}"));
        self.page.take(&asked, reply);
    }

    fn turn(&mut self, hostile: bool, dice: &mut Dice) -> Result<(), String> {
        match dice.below(16) {
            0 | 1 => self.live(dice),
            2..=4 => self.page.round(),
            5..=8 => self.act(dice),
            _ => self.answer(hostile, dice),
        }
        for asked in self.page.asks() {
            if self.gone.contains(&asked.target.node) {
                return Err(format!("BREACH: a machine that is gone is asked {asked:?}"));
            }
            if let Op::Submit { id, text, .. } = &asked.op {
                let Some(typed) = self.typed.get(id) else {
                    return Err(format!("BREACH: nobody typed {asked:?}"));
                };
                if *text != typed.text || key(&asked.target) != typed.key {
                    return Err(format!("BREACH: {typed:?} goes as {asked:?}"));
                }
                if typed.over || typed.dismissed {
                    return Err(format!("BREACH: {typed:?} goes again"));
                }
            }
            self.asked.push(asked);
        }
        for tell in self.page.tells() {
            self.client.hear(tell)?;
        }
        self.holds(hostile)
    }

    fn holds(&mut self, hostile: bool) -> Result<(), String> {
        let all = self.page.all();
        let text = serde_json::to_string(&all).unwrap_or_default();
        if let Some(node) = self
            .gone
            .iter()
            .find(|node| text.contains(&format!("read of <{node}>")))
        {
            return Err(format!(
                "BREACH: what was read of {node} is there, and it is gone"
            ));
        }
        for tell in all {
            let Tell::Chat {
                target,
                first,
                rows,
                pending,
                ..
            } = tell
            else {
                continue;
            };
            // After a reply that does not fit it shows what it had, until all is read.
            let mut views = self.page.views.iter();
            let view = views.find(|view| Some(&view.key) == target.as_ref());
            if view.is_some_and(|view| view.reader.at().is_none()) {
                continue;
            }
            let client = &self.client;
            if (&client.target, client.first, &client.rows) != (&target, first, &rows) {
                return Err(format!(
                    "FAULT: the page has {:?} {} {:?}, and not {target:?} {first} {rows:?}",
                    client.target, client.first, client.rows
                ));
            }
            if client.pending != pending {
                return Err(format!(
                    "FAULT: {:?} waits, and not {pending:?}",
                    client.pending
                ));
            }
        }
        let words = &self.page.desk().all;
        for (key, draft) in &self.drafts {
            let kept = words.get(key).map(|it| &it.draft);
            if kept != Some(draft) {
                return Err(format!(
                    "LOST: the draft {draft} of {key}, which is {kept:?}"
                ));
            }
        }
        let took = |id: &str| {
            let mut agents = self.machines.iter().flat_map(|it| &it.agents);
            agents.any(|agent| agent.took.contains(id))
        };
        for (id, typed) in &self.typed {
            let out = words
                .get(&typed.key)
                .map(|it| &it.out)
                .into_iter()
                .flatten();
            let sent = out.into_iter().find(|out| out.id == *id);
            if sent.is_none() && !typed.dismissed && !typed.over {
                return Err(format!("LOST: {typed:?}"));
            }
            if !hostile && sent.is_some_and(|it| it.end == Some(End::Refused)) && took(id) {
                return Err(format!(
                    "BREACH: {typed:?} is called refused, and was taken"
                ));
            }
        }
        Ok(())
    }
}

fn play(seed: u64, turns: &[u64], hostile: bool) -> (Trial, Option<String>) {
    let mut trial = Trial::default();
    let played = catch_unwind(AssertUnwindSafe(|| {
        trial.page.at(NOW);
        trial.pair(&mut Dice::new(seed, u64::MAX));
        for turn in turns {
            trial.log.push(format!("turn {turn}"));
            let mut dice = Dice::new(seed, *turn);
            if let Err(why) = trial.turn(hostile, &mut dice) {
                return Some(why);
            }
        }
        None
    }));
    let wrong = played.unwrap_or_else(|why| {
        let text = why.downcast_ref::<String>().cloned();
        let text = text.or_else(|| why.downcast_ref::<&str>().map(|it| (*it).to_owned()));
        Some(format!("CRASH: {}", text.unwrap_or_default()))
    });
    (trial, wrong)
}

/// The kind of a fault, so that each is looked at once.
fn kind(why: &str) -> String {
    let words = why
        .split(' ')
        .filter(|it| !it.chars().any(|it| it.is_ascii_digit()));
    words.take(6).collect::<Vec<_>>().join(" ")
}

#[test]
#[ignore = "runs for MINUTES, from SEED"]
fn machines_that_say_anything_leave_the_page_right() {
    let number = |name: &str, or: u64| {
        let given = std::env::var(name).ok();
        given.and_then(|it| it.parse().ok()).unwrap_or(or)
    };
    let (first, hostile) = (number("SEED", 1), number("HOSTILE", 1) == 1);
    let limit = Duration::from_secs(60 * number("MINUTES", 1));
    let (began, mut seed) = (Instant::now(), first);
    let mut found: BTreeMap<String, usize> = BTreeMap::new();
    let mut tally: BTreeMap<&str, usize> = BTreeMap::new();
    std::panic::set_hook(Box::new(|_| {}));
    while began.elapsed() < limit {
        let turns: Vec<u64> = (0..300).collect();
        let (trial, wrong) = play(seed, &turns, hostile);
        for (what, count) in trial.tally {
            *tally.entry(what).or_default() += count;
        }
        if let Some(why) = wrong {
            let times = found.entry(kind(&why)).or_default();
            *times += 1;
            if *times == 1 {
                println!("FOUND seed {seed}: {why:.600}");
                let mut few = turns;
                let mut size = few.len();
                while size > 0 {
                    let mut at = 0;
                    while at < few.len() {
                        let mut rest = few.clone();
                        rest.drain(at..(at + size).min(few.len()));
                        let (_, now) = play(seed, &rest, hostile);
                        match now.is_some_and(|now| kind(&now) == kind(&why)) {
                            true => few = rest,
                            false => at += size,
                        }
                    }
                    size /= 2;
                }
                let (trial, why) = play(seed, &few, hostile);
                println!("  smallest: {few:?}: {:.900}", why.unwrap_or_default());
                for line in trial.log {
                    println!("    {line:.500}");
                }
            }
        }
        seed += 1;
    }
    let _ = std::panic::take_hook();
    println!(
        "{} cases of 300 turns from seed {first}, hostile: {hostile}",
        seed - first
    );
    println!("answers: {tally:?}");
    println!("found: {found:#?}");
    assert!(found.is_empty());
}
