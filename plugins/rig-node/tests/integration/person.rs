//! Whatever happens, and in whatever order, each word that a person typed is in one
//! place, and that is one of the agent they typed it for. What a browser does is left
//! out: the boxes and the numbers are the tab's own, `web/person.js` runs them, and
//! the page is the one that Rig has.

use rig_nodes::{
    AgentRow, AgentState, Cursor, Desk, Lost, Op, Page, Reject, Reply, Request, Row, RowKind,
};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

const MINUTE: u64 = 60_000;

/// Numbers by a seed: splitmix64.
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
}

/// The program that has the tabs.
struct Tabs {
    child: Child,
    input: ChildStdin,
    output: BufReader<ChildStdout>,
}

impl Drop for Tabs {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Tabs {
    #[allow(
        clippy::disallowed_methods,
        reason = "a test starts a program that no session owns"
    )]
    fn open() -> Option<Self> {
        let mut child = Command::new("node")
            .arg(concat!(env!("CARGO_MANIFEST_DIR"), "/web/person.js"))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .ok()?;
        let input = child.stdin.take()?;
        let output = BufReader::new(child.stdout.take()?);
        Some(Self {
            child,
            input,
            output,
        })
    }

    fn ask(&mut self, what: &Value) -> Result<Value, String> {
        let mut line = String::new();
        let asked = writeln!(self.input, "{what}").and_then(|()| self.output.read_line(&mut line));
        asked.map_err(|why| why.to_string())?;
        let answer: Value = serde_json::from_str(&line).map_err(|why| why.to_string())?;
        match answer.get("value") {
            Some(value) => Ok(value.clone()),
            None => Err(format!("FAULT: {what}: {answer}")),
        }
    }
}

/// An agent, as its machine has it.
struct Agent {
    id: String,
    rows: Vec<Row>,
    at: u64,
    took: BTreeSet<String>,
}

struct Machine {
    node: String,
    run: String,
    agents: Vec<Agent>,
    on: bool,
}

/// A message, and what the person did about it since.
struct Said {
    text: String,
    /// When they wanted it to go last.
    wanted: u64,
    dismissed: bool,
    /// Rig heard of that.
    is_told: bool,
}

/// A tab. It is the one in use or not any more, and then it is still in sight.
#[derive(Clone)]
struct Tab {
    name: String,
    on: bool,
}

struct World<'a> {
    tabs: &'a mut Tabs,
    now: u64,
    count: u64,
    /// None while Rig is away.
    page: Option<Page>,
    disk: Desk,
    asked: Vec<Request>,
    machines: Vec<Machine>,
    tab: Tab,
    older: Vec<Tab>,
    /// What the tab said and has no answer to.
    under: Option<Value>,
    /// What came late, and may come once more.
    late: Vec<(String, Value)>,
    keys: BTreeMap<String, String>,
    /// Each word, and the agent it was typed for.
    words: BTreeMap<String, String>,
    /// Those that were in a tab that ended while Rig was away.
    forgiven: BTreeSet<String>,
    said: Vec<Said>,
    /// What each agent took, in this order.
    heard: Vec<(String, String)>,
    log: Vec<String>,
}

fn text(value: &Value, name: &str) -> String {
    value
        .get(name)
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned()
}

fn list(value: &Value, name: &str) -> Vec<Value> {
    value
        .get(name)
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default()
}

impl<'a> World<'a> {
    fn new(tabs: &'a mut Tabs, name: String) -> Result<Self, String> {
        let agent = |id: &str| Agent {
            id: id.to_owned(),
            rows: Vec::new(),
            at: 1,
            took: BTreeSet::new(),
        };
        let machine = |node: &str, agents: &[&str]| Machine {
            node: node.to_owned(),
            run: format!("run of {node}"),
            agents: agents.iter().map(|id| agent(id)).collect(),
            on: true,
        };
        let mut world = Self {
            tabs,
            now: 1_000_000_000,
            count: 0,
            page: None,
            disk: Desk::default(),
            asked: Vec::new(),
            machines: vec![machine("own", &["anna", "bruno"]), machine("far", &["tom"])],
            tab: Tab { name, on: true },
            older: Vec::new(),
            under: None,
            late: Vec::new(),
            keys: BTreeMap::new(),
            words: BTreeMap::new(),
            forgiven: BTreeSet::new(),
            said: Vec::new(),
            heard: Vec::new(),
            log: Vec::new(),
        };
        world.start()?;
        Ok(world)
    }

    fn count(&mut self) -> u64 {
        self.count += 1;
        self.count
    }

    fn ask(&mut self, tab: &str, mut what: Value) -> Result<Value, String> {
        if let Some(what) = what.as_object_mut() {
            what.insert("tab".to_owned(), json!(tab));
            what.insert("now".to_owned(), json!(self.now));
        }
        self.tabs.ask(&what)
    }

    fn mine(&mut self, what: Value) -> Result<Value, String> {
        let name = self.tab.name.clone();
        self.ask(&name, what)
    }

    fn know(&mut self) {
        let known = self
            .machines
            .iter()
            .map(|it| (it.node.clone(), it.node.clone()));
        let known = known.collect();
        if let Some(page) = &mut self.page {
            page.at(self.now);
            page.machines(known);
        }
    }

    /// Rig is there again, with what is on the disk.
    fn start(&mut self) -> Result<(), String> {
        self.page = Some(Page::with(self.disk.clone()));
        self.know();
        if let Some(page) = &mut self.page {
            page.round();
        }
        self.connect()
    }

    /// The tab hears all that there is.
    fn connect(&mut self) -> Result<(), String> {
        self.under = None;
        self.know();
        let Some(page) = self.page.as_mut().filter(|_| self.tab.on) else {
            return Ok(());
        };
        self.disk = page.desk().clone();
        let messages = json!(page.all());
        self.mine(json!({"do": "tell", "messages": messages}))?;
        Ok(())
    }

    /// Rig does what the tab says, if it is the one in use.
    fn takes(&mut self, tab: &str, batch: &Value) -> Option<u64> {
        if tab != self.tab.name {
            return None;
        }
        let page = self.page.as_mut()?;
        page.at(self.now);
        let stream = text(batch, "stream");
        let mut number = batch.get("first")?.as_u64()?;
        for action in list(batch, "did") {
            page.did(&stream, number, serde_json::from_value(action).ok());
            number += 1;
        }
        Some(number - 1)
    }

    /// What goes between the tab and Rig, as far as it goes: 0 is that it gets lost, 1
    /// that Rig falls before the disk has it, 2 that the answer gets lost, and else
    /// all goes well.
    fn deliver(&mut self, how: usize) -> Result<(), String> {
        self.deliver_most(how, 16)
    }

    fn deliver_most(&mut self, how: usize, most: u64) -> Result<(), String> {
        if self.page.is_none() || !self.tab.on {
            return Ok(());
        }
        let batch = self.mine(json!({"do": "batch", "most": most}))?;
        if batch.is_null() || how == 0 {
            return Ok(());
        }
        let name = self.tab.name.clone();
        let Some(taken) = self.takes(&name, &batch) else {
            return Ok(());
        };
        if how == 1 {
            self.fall();
            return Ok(());
        }
        self.save();
        self.late.push((name, batch));
        if how > 2 {
            self.mine(json!({"do": "taken", "number": taken}))?;
        }
        Ok(())
    }

    fn save(&mut self) {
        if let Some(page) = &self.page {
            self.disk = page.desk().clone();
        }
    }

    fn fall(&mut self) {
        self.page = None;
        self.asked.clear();
    }

    /// Rig asks the machines, and tells the tab.
    fn pump(&mut self) -> Result<(), String> {
        self.know();
        let Some(page) = &mut self.page else {
            return Ok(());
        };
        let asks = page.asks();
        // As the tab's side of Rig does, before it asks and before it tells.
        self.disk = page.desk().clone();
        let desk = json!(page.desk());
        for asked in asks {
            if let Op::Submit { text, id, .. } = &asked.op {
                // None before it may be open still, whatever comes of that one later.
                let all = desk.get("all").and_then(Value::as_object);
                let mut lists = all.into_iter().flatten().map(|(_, it)| list(it, "out"));
                let is_it = |out: &Value| out.get("id") == Some(&json!(id));
                let of = lists
                    .find(|outs| outs.iter().any(is_it))
                    .unwrap_or_default();
                let mut before = of.iter().take_while(|out| !is_it(out));
                if let Some(open) = before.find(|out| out.get("end") == Some(&Value::Null)) {
                    return Err(format!("ORDER: {text} goes, and before it is {open}"));
                }
                // The same can have been sent from an older tab before.
                let said = self.said.iter().rfind(|said| said.text == *text);
                let said = said.ok_or_else(|| format!("BREACH: nobody sent {text}"))?;
                if said.is_told {
                    return Err(format!("BREACH: {text} goes, and was dismissed"));
                }
                if self.now > said.wanted + MINUTE {
                    let ago = self.now - said.wanted;
                    return Err(format!("LATE: {text} goes by itself after {ago} ms"));
                }
            }
            self.asked.push(asked);
        }
        let told = json!(page.tells());
        if self.tab.on {
            self.mine(json!({"do": "tell", "messages": told}))?;
        }
        Ok(())
    }

    /// The machine does what it is asked, and answers.
    fn does(&mut self, asked: &Request) -> Result<Option<Reply>, String> {
        let mut machines = self.machines.iter_mut();
        let Some(machine) = machines.find(|it| it.node == asked.target.node && it.on) else {
            return Ok(None);
        };
        if asked.op == Op::List {
            let agents = machine.agents.iter().map(|agent| AgentRow {
                agent: agent.id.clone(),
                title: agent.id.clone(),
                state: AgentState::Done,
                kept: false,
                tool: None,
            });
            return Ok(Some(Reply::Agents {
                session: "session".to_owned(),
                agents: agents.collect(),
            }));
        }
        let run = machine.run.clone();
        let mut agents = machine.agents.iter_mut();
        let Some(agent) = agents.find(|it| it.id == asked.target.agent) else {
            return Ok(Some(Reply::Rejected(Reject::Missing)));
        };
        if let Op::Submit { id, text, .. } = &asked.op
            && agent.took.insert(id.clone())
        {
            agent.at += 1;
            agent.rows.push(Row {
                id: format!("row of {id}"),
                kind: RowKind::User,
                text: text.clone(),
                by: None,
                call: None,
                cut: false,
                sent: Some(id.clone()),
            });
            let (name, text) = (agent.id.clone(), text.clone());
            let order = |text: &str| self.said.iter().rposition(|said| said.text == text);
            let mut before = self.heard.iter().filter(|(agent, _)| *agent == name);
            if before.any(|(_, it)| order(it) >= order(&text)) {
                return Err(format!(
                    "ORDER: {text} comes to {name} after {:?}",
                    self.heard
                ));
            }
            self.heard.push((name, text));
        }
        let through = Cursor { run, at: agent.at };
        Ok(Some(match &asked.op {
            Op::Submit { .. } => Reply::Accepted { through },
            Op::Read { after } if after.as_ref() == Some(&through) => Reply::Delta {
                through,
                turn: None,
                at: agent.rows.len(),
                rows: Vec::new(),
            },
            Op::Read { .. } => Reply::Snapshot {
                through,
                turn: None,
                first: 0,
                rows: agent.rows.clone(),
            },
            _ => Reply::Rejected(Reject::Stale),
        }))
    }

    fn answer(&mut self, at: usize, how: usize) -> Result<(), String> {
        if at >= self.asked.len() {
            return Ok(());
        }
        let asked = self.asked.remove(at);
        let reply = match how {
            0 => Err(Lost::Unsent),
            1 => Err(Lost::Unknown),
            2 => {
                self.does(&asked)?;
                Err(Lost::Unknown)
            }
            3 => Ok(Reply::Rejected(Reject::Busy)),
            _ => self.does(&asked)?.ok_or(Lost::Unsent),
        };
        self.log.push(format!(
            "  {:?} of {}: {reply:?}",
            asked.op, asked.target.agent
        ));
        if let Some(page) = &mut self.page {
            page.take(&asked, reply);
        }
        Ok(())
    }

    fn type_word(&mut self) -> Result<(), String> {
        let word = format!("w{}w", self.count());
        let key = self.mine(json!({"do": "type", "text": format!("{word} ")}))?;
        let Some(agent) = key.as_str().and_then(|key| self.keys.get(key)) else {
            return Ok(());
        };
        self.log.push(format!("  {word} for {agent}"));
        self.words.insert(word, agent.clone());
        Ok(())
    }

    fn enter(&mut self) -> Result<(), String> {
        let look = self.mine(json!({"do": "look"}))?;
        let key = text(&look, "target");
        let said = look
            .pointer(&format!("/boxes/{key}"))
            .and_then(Value::as_str);
        let said = said.unwrap_or_default().to_owned();
        if self.mine(json!({"do": "enter"}))? == json!(true) {
            let agent = self.keys.get(&key).cloned().unwrap_or_default();
            self.log.push(format!("  {said}to {agent}"));
            self.said.push(Said {
                text: said,
                wanted: self.now,
                dismissed: false,
                is_told: false,
            });
        }
        Ok(())
    }

    /// A button of a message that is in sight.
    fn press(&mut self, dice: &mut Dice) -> Result<(), String> {
        let look = self.mine(json!({"do": "look"}))?;
        let (told, mine) = (list(&look, "pending"), list(&look, "mine"));
        let is_there = self.page.is_some() && self.tab.on;
        // What was said and has no answer yet has no button while Rig is there.
        let mine = mine.iter().filter(|_| !is_there);
        let all: Vec<_> = told.iter().chain(mine).collect();
        let Some(one) = all.get(dice.below(all.len())) else {
            return Ok(());
        };
        let (id, said) = (text(one, "id"), text(one, "text"));
        let sends = one.get("sends") == Some(&json!(true)) && !dice.one_in(3);
        // One that is on its way has no button.
        if !sends && text(one, "state") == "sending" {
            return Ok(());
        }
        let t = if sends { "again" } else { "dismiss" };
        self.log.push(format!("  {t} {said}"));
        self.mine(json!({"do": "press", "t": t, "id": id}))?;
        for it in self.said.iter_mut().filter(|it| it.text == said) {
            match sends {
                true => it.wanted = self.now,
                false => (it.dismissed, it.is_told) = (true, is_there),
            }
        }
        // What was dismissed may be on its way by the time Rig hears of it.
        self.deliver(3)
    }

    /// The tab ends. What Rig has not taken is gone if Rig is away.
    fn ends(&mut self) -> Result<(), String> {
        if self.page.is_some() && self.tab.on {
            // It says all that it has as it goes.
            return self.deliver_most(3, 1000);
        }
        let look = self.mine(json!({"do": "look"}))?;
        let boxes = look.get("boxes").map(Value::to_string).unwrap_or_default();
        let held = look.get("held").map(Value::to_string).unwrap_or_default();
        let all = format!("{boxes}{held}");
        let lost = self.words.keys().filter(|word| all.contains(*word));
        self.forgiven.extend(lost.cloned().collect::<Vec<_>>());
        Ok(())
    }

    fn next_tab(&mut self) -> Result<(), String> {
        let count = self.count();
        let first = self.tab.name.split('x').next().unwrap_or_default();
        let name = format!("{first}x{count}");
        self.tab = Tab { name, on: true };
        self.connect()
    }

    fn turn(&mut self, dice: &mut Dice) -> Result<(), String> {
        let what = dice.below(40);
        self.log.push(format!("step {what}"));
        match what {
            0..=7 => self.type_word()?,
            8..=11 => self.enter()?,
            12..=15 => {
                let look = self.mine(json!({"do": "look"}))?;
                let agents = list(&look, "agents");
                if let Some(agent) = agents.get(dice.below(agents.len())) {
                    self.log.push(format!("  {}", text(agent, "name")));
                    self.mine(json!({"do": "choose", "target": text(agent, "target")}))?;
                }
            }
            16 | 17 => self.press(dice)?,
            18..=23 => self.deliver(dice.below(8))?,
            24..=30 => {
                let at = dice.below(self.asked.len());
                self.answer(at, dice.below(12))?;
            }
            31 => {
                // A moment, some of a minute, or a night.
                let all = [10, 900, 20_000, 59_000, 61_000, 30_000_000];
                self.now += all.get(dice.below(all.len())).copied().unwrap_or_default();
            }
            32 => match self.page.is_some() {
                true => self.fall(),
                false => self.start()?,
            },
            33 if self.page.is_none() => self.start()?,
            33 => {
                // The network of the tab.
                self.tab.on = !self.tab.on;
                self.connect()?;
            }
            34 if self.page.is_some() => {
                // It is loaded anew.
                self.ends()?;
                self.next_tab()?;
            }
            35 if self.page.is_some() => {
                // A newer tab, while this one is there still.
                let older = self.tab.clone();
                self.older.push(older);
                self.next_tab()?;
            }
            36 => {
                if let Some((tab, batch)) = self.late.get(dice.below(self.late.len())).cloned() {
                    self.takes(&tab, &batch);
                    self.save();
                }
            }
            37 => self.live(dice),
            _ => {
                if let Some(page) = &mut self.page {
                    page.round();
                }
            }
        }
        self.pump()?;
        self.holds()
    }

    /// Something happens at the machines.
    fn live(&mut self, dice: &mut Dice) {
        let count = self.count();
        let what = dice.below(5);
        let at = dice.below(self.machines.len());
        let Some(machine) = self.machines.get_mut(at) else {
            return;
        };
        self.log.push(format!("  {what} at {}", machine.node));
        match what {
            0 if machine.agents.len() > 1 || at > 0 => {
                machine.agents.pop();
            }
            1 => {
                machine.run = format!("run {count}");
                // A summary can have taken the place of what was said.
                if dice.one_in(2) {
                    machine.agents.iter_mut().for_each(|it| it.rows.clear());
                }
            }
            2 if at > 0 => machine.on = !machine.on,
            // It is taken out, and paired anew.
            3 if at > 0 => {
                machine.node = format!("far{count}");
                for (at, agent) in machine.agents.iter_mut().enumerate() {
                    agent.id = format!("tom{count}n{at}");
                    (agent.rows, agent.took) = (Vec::new(), BTreeSet::new());
                }
                self.know();
            }
            _ => machine.agents.push(Agent {
                id: format!("new{count}"),
                rows: Vec::new(),
                at: 1,
                took: BTreeSet::new(),
            }),
        }
    }

    /// Each word is where it was typed for, and nowhere else.
    fn holds(&mut self) -> Result<(), String> {
        let look = self.mine(json!({"do": "look"}))?;
        for agent in list(&look, "agents") {
            let (key, name) = (text(&agent, "target"), text(&agent, "name"));
            if name != "an agent" {
                self.keys.entry(key).or_insert(name);
            }
        }
        let desk = match &self.page {
            Some(page) => json!(page.desk()),
            None => json!(self.disk),
        };
        // Each place: whose it is, what is there, and whether it is a message.
        let mut places: Vec<(String, String, bool)> = Vec::new();
        let who = |key: &str| {
            self.keys
                .get(key)
                .cloned()
                .unwrap_or_else(|| key.to_owned())
        };
        let boxes = look.get("boxes").and_then(Value::as_object);
        for (key, said) in boxes.into_iter().flatten() {
            places.push((
                who(key),
                said.as_str().unwrap_or_default().to_owned(),
                false,
            ));
        }
        for held in list(&look, "held") {
            places.push((who(&text(&held, "target")), text(&held, "text"), true));
        }
        let all = desk.get("all").and_then(Value::as_object);
        for (key, letters) in all.into_iter().flatten() {
            // A box that was not made yet gets what Rig has.
            if boxes.is_none_or(|boxes| !boxes.contains_key(key)) {
                places.push((who(key), text(letters, "draft"), false));
            }
            for out in list(letters, "out") {
                places.push((who(key), text(&out, "text"), true));
            }
        }
        for (agent, said) in &self.heard {
            places.push((agent.clone(), said.clone(), true));
        }
        let mut seen = String::new();
        for tab in self.older.clone() {
            let look = self.ask(&tab.name, json!({"do": "look"}))?;
            seen += &look.to_string();
        }
        for (word, agent) in &self.words {
            let there = places
                .iter()
                .filter(|(_, said, _)| said.contains(word.as_str()));
            let there: Vec<_> = there.collect();
            if let Some((other, ..)) = there.iter().find(|(it, ..)| it != agent) {
                return Err(format!("WRONG: {word} was for {agent}, and is at {other}"));
            }
            let messages: BTreeSet<_> = there.iter().filter(|it| it.2).map(|it| &it.1).collect();
            let typed = there.iter().filter(|it| !it.2).count();
            if messages.len() + typed > 1 {
                return Err(format!("TWICE: {word} of {agent} is in {there:?}"));
            }
            let mut dismissed = self.said.iter().filter(|said| said.dismissed);
            let is_known = seen.contains(word.as_str())
                || self.forgiven.contains(word)
                || dismissed.any(|said| said.text.contains(word.as_str()));
            if there.is_empty() && !is_known {
                return Err(format!("LOST: {word} of {agent} is nowhere"));
            }
        }
        for (at, (agent, said)) in self.heard.iter().enumerate() {
            if self.heard.iter().skip(at + 1).any(|(_, it)| it == said) {
                return Err(format!("TWICE: {said} came to {agent} more than once"));
            }
        }
        Ok(())
    }

    /// Once all is well again, and has its time.
    fn quiet(&mut self) -> Result<(), String> {
        for machine in &mut self.machines {
            machine.on = true;
        }
        if self.page.is_none() {
            self.start()?;
        }
        if !self.tab.on {
            self.tab.on = true;
            self.connect()?;
        }
        for _ in 0..12 {
            self.deliver(3)?;
            if let Some(page) = &mut self.page {
                page.round();
            }
            for _ in 0..8 {
                self.pump()?;
                while !self.asked.is_empty() {
                    self.answer(0, 9)?;
                }
            }
            self.pump()?;
            self.now += 1000;
        }
        self.holds()?;
        let look = self.mine(json!({"do": "look"}))?;
        let desk = self
            .page
            .as_ref()
            .map(|page| json!(page.desk()))
            .unwrap_or_default();
        let shown = text(&desk, "shown");
        if text(&look, "target") != shown || shown.is_empty() {
            return Err(format!(
                "APART: in sight is {}, and Rig has {shown}",
                text(&look, "target")
            ));
        }
        if look.get("waits") != Some(&json!(0)) {
            return Err("APART: the tab waits for Rig still".to_owned());
        }
        for (key, said) in look
            .get("boxes")
            .and_then(Value::as_object)
            .into_iter()
            .flatten()
        {
            let kept = desk.pointer(&format!("/all/{key}/draft"));
            let kept = kept.and_then(Value::as_str).unwrap_or_default();
            if said.as_str() != Some(kept) {
                return Err(format!("APART: the box has {said}, and Rig {kept}"));
            }
        }
        // In sight is what the agent has, and what it has not.
        let agent = self.keys.get(&shown).cloned().unwrap_or_default();
        let mut agents = self.machines.iter().flat_map(|it| &it.agents);
        let rows = agents.find(|it| it.id == agent);
        let rows = rows.map_or_else(Vec::new, |it| {
            it.rows.iter().map(|row| row.id.clone()).collect()
        });
        if look.get("rows") != Some(&json!(rows)) {
            return Err(format!(
                "APART: in sight are {:?}, and {agent} has {rows:?}",
                look.get("rows")
            ));
        }
        let outs = list(
            &desk
                .pointer(&format!("/all/{shown}"))
                .cloned()
                .unwrap_or_default(),
            "out",
        );
        let told = list(&look, "pending");
        if outs.len() != told.len() {
            return Err(format!(
                "APART: in sight are {told:?}, and Rig has {outs:?}"
            ));
        }
        let mut stuck = told.iter().filter(|one| {
            let state = text(one, "state");
            let why = one.get("why").is_some_and(Value::is_string);
            state == "sending" || state == "arrived" && !why
        });
        if let Some(one) = stuck.next() {
            return Err(format!("STUCK: {one}"));
        }
        Ok(())
    }
}

fn play(tabs: &mut Tabs, seed: u64, steps: &[u64]) -> (Vec<String>, Option<String>) {
    // The names of the tabs are new each time.
    static PLAYED: AtomicU64 = AtomicU64::new(0);
    let name = format!("s{seed}n{}", PLAYED.fetch_add(1, Ordering::SeqCst));
    let mut world = match World::new(tabs, name) {
        Ok(world) => world,
        Err(why) => return (Vec::new(), Some(why)),
    };
    let mut played = Ok(());
    for step in steps {
        if played.is_ok() {
            played = world.turn(&mut Dice::new(seed, *step));
        }
    }
    let played = played.and_then(|()| world.quiet());
    (world.log, played.err())
}

/// The fewest of `steps` that fail in the same way.
fn shrink(seed: u64, mut steps: Vec<u64>, kind: &str) -> Vec<u64> {
    let mut size = steps.len().div_ceil(2);
    while size > 0 {
        let mut at = 0;
        while at < steps.len() {
            let mut rest = steps.clone();
            rest.drain(at..(at + size).min(steps.len()));
            let why = Tabs::open().and_then(|mut tabs| play(&mut tabs, seed, &rest).1);
            match why.is_some_and(|why| why.starts_with(kind)) {
                true => steps = rest,
                false => at += size,
            }
        }
        size /= 2;
    }
    steps
}

/// `SEED`, `CASES` and `MINUTES` play others, or more.
#[test]
fn each_word_is_in_one_place_and_of_whom_it_was_typed_for() {
    let number = |name: &str, or: u64| {
        let given = std::env::var(name).ok();
        given.and_then(|it| it.parse().ok()).unwrap_or(or)
    };
    let (seed, cases) = (number("SEED", 1), number("CASES", 300));
    let limit = Duration::from_secs(60 * number("MINUTES", 2));
    let began = Instant::now();
    let (mut played, mut heard, mut found) = (0, 0, BTreeSet::new());
    for seed in seed..seed + cases {
        if began.elapsed() > limit {
            break;
        }
        // A tab of its own for each, as they never end.
        let tabs = Tabs::open();
        assert!(tabs.is_some(), "no Node.js");
        let Some(mut tabs) = tabs else { return };
        let steps: Vec<u64> = (0..120).collect();
        let (log, why) = play(&mut tabs, seed, &steps);
        played += 1;
        heard += log.iter().filter(|line| line.contains("Accepted")).count();
        let Some(why) = why else { continue };
        // Each kind is looked at once.
        let kind: Vec<_> = why.split(' ').take(4).collect();
        let kind = kind.join(" ").replace(|it: char| it.is_ascii_digit(), "");
        if found.len() > 3 || !found.insert(kind) {
            continue;
        }
        if number("ONE", 0) == 1 {
            println!("seed {seed}: {why}");
            break;
        }
        let first = why.split(' ').next().unwrap_or_default().to_owned();
        let few = shrink(seed, steps, &first);
        let (log, again) = play(&mut tabs, seed, &few);
        println!("seed {seed}: {why}\nsmallest: {few:?}: {again:?}");
        for line in log {
            println!("{line:.300}");
        }
    }
    println!("{played} cases from seed {seed}, {heard} messages arrived");
    assert!(found.is_empty(), "{found:?}");
    assert!(heard > 0);
}
