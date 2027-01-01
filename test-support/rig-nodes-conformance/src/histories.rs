//! Long random histories. [`history`] makes one of a seed: what the person, the
//! network and the machines do, in an order nobody chose. It knows only what is
//! needed to ask for what is possible, and the judge says what has to hold.
//!
//! What one step leaves open, such as a message that is not answered yet, often
//! meets the next step, as half of them come with no rest before them.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::play::Outcome;
use crate::scenario::{
    Action, AgentRef, Call, Exchange, Fault, Grant, Scenario, Step, Until, separate,
};
use crate::world::{Evidence, What};
use crate::{Gate, Judgement};

pub mod before;

/// A kind of transition.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    /// Words that need no tool.
    Type,
    /// Words whose answer takes a write.
    Write,
    /// A write whose answer is lost.
    Lost,
    /// A write that goes on until something else happens.
    Hold,
    /// Several writes in one reply, at least one of which goes on. Another may have
    /// failed, be lost or be done by then.
    Both,
    /// Words that no model answers, however often it is asked.
    Fails,
    /// Words to an agent whose write runs.
    Steer,
    Queue,
    Stop,
    Retry,
    Release,
    Report,
    Compact,
    Fork,
    Rewind,
    Cut,
    Heal,
    Crash,
    Power,
    Restart,
    Unpair,
    /// A machine is taken out while the session its last words go to stands still.
    Takeout,
    /// The session of a machine that is down goes on in a Rig without the links.
    Apart,
    /// The same while nobody can read who is let in.
    Sealed,
    Pair,
    Turn,
    Reopen,
    Companion,
    Say,
    /// Many turns in a row, or a very long message.
    Long,
    /// Another session on the machine, which no other machine reaches.
    Second,
    /// Words from elsewhere to an agent of that session.
    Door,
}

impl Kind {
    pub const ALL: [Self; 32] = [
        Self::Type,
        Self::Write,
        Self::Lost,
        Self::Hold,
        Self::Both,
        Self::Fails,
        Self::Steer,
        Self::Queue,
        Self::Stop,
        Self::Retry,
        Self::Release,
        Self::Report,
        Self::Compact,
        Self::Fork,
        Self::Rewind,
        Self::Cut,
        Self::Heal,
        Self::Crash,
        Self::Power,
        Self::Restart,
        Self::Unpair,
        Self::Takeout,
        Self::Apart,
        Self::Sealed,
        Self::Pair,
        Self::Turn,
        Self::Reopen,
        Self::Companion,
        Self::Say,
        Self::Long,
        Self::Second,
        Self::Door,
    ];

    /// Rare transitions weigh more than they would in use.
    fn weight(self) -> u64 {
        match self {
            Self::Type | Self::Turn | Self::Reopen | Self::Companion => 2,
            Self::Long | Self::Second | Self::Compact => 1,
            Self::Hold | Self::Crash | Self::Power => 5,
            // The one gate for machines that were taken out is new, so they are often.
            Self::Queue | Self::Unpair | Self::Takeout | Self::Apart | Self::Sealed => 9,
            Self::Restart | Self::Heal => 6,
            Self::Pair => 8,
            _ => 3,
        }
    }

    /// Whether only the real adapter has it, and not the sample.
    fn is_real(self) -> bool {
        matches!(
            self,
            Self::Fork
                | Self::Rewind
                | Self::Second
                | Self::Door
                | Self::Both
                | Self::Fails
                | Self::Takeout
                | Self::Apart
                | Self::Sealed
        )
    }
}

/// A random history, and where in it each transition is.
#[derive(Clone, Debug)]
pub struct History {
    pub story: Scenario,
    /// Each transition with the number of its action among all of the story.
    pub kinds: Vec<(Kind, usize)>,
}

impl History {
    /// The transitions that were made in `evidence`, in order, and whether each
    /// was taken and not refused.
    pub fn made(&self, evidence: &Evidence) -> Vec<(Kind, bool)> {
        let did = evidence.0.iter().filter_map(|fact| match &fact.what {
            What::Did { outcome, .. } => Some(*outcome),
            _ => None,
        });
        let did: Vec<Outcome> = did.collect();
        let kinds = self.kinds.iter();
        let made = kinds.filter_map(|(kind, at)| Some((*kind, did.get(*at)?)));
        made.map(|(kind, outcome)| (kind, *outcome == Outcome::Done))
            .collect()
    }
}

struct Mind {
    at: AgentRef,
    tool: String,
    /// The operations of its writes that run.
    held: Vec<String>,
    /// Something waits for its turn to end, or for the next message.
    waits: bool,
    /// Something that another machine sent is among that.
    others: bool,
    /// What was said to it since its last summary, and can be taken back.
    said: Vec<String>,
}

#[derive(Default)]
struct Machine {
    down: bool,
    cut: bool,
    removed: bool,
}

struct View {
    name: String,
    node: String,
    agent: usize,
    /// What was typed there last.
    last: Option<String>,
}

struct Maker {
    dice: u64,
    story: Scenario,
    kinds: Vec<(Kind, usize)>,
    dids: usize,
    minds: Vec<Mind>,
    machines: BTreeMap<String, Machine>,
    views: Vec<View>,
    companion: Option<usize>,
    /// Operations that were held and not let go.
    open: Vec<String>,
    /// Whether all was quiet last.
    quiet: bool,
    number: usize,
    real: bool,
    /// The agent that the next transition is about, if it can be.
    near: Option<usize>,
}

const PERSON: [(&str, &str); 2] = [("laptop", "window"), ("tablet", "slate")];

/// The history of `seed`. With `real` it also has what the sample cannot do.
pub fn history(seed: u64, real: bool) -> History {
    let mut maker = Maker::new(seed, real);
    let pairs = u64::try_from(Kind::ALL.len()).unwrap_or(1);
    // Each seed also aims at one pair, so that none is left to luck.
    let pair = [seed % pairs, seed / pairs % pairs];
    let aim = pair.map(|at| Kind::ALL.get(usize::try_from(at).unwrap_or(0)).copied());
    let length = 10 + maker.roll(22);
    let mut next = None;
    for _ in 0..length {
        let kind = match (next.take(), aim) {
            (Some(kind), _) if maker.can(kind) => kind,
            (_, [Some(first), second]) if maker.chance(25) && maker.can(first) => {
                next = second;
                first
            }
            _ => maker.choose(),
        };
        maker.take(kind);
        if next.is_none() {
            next = maker.follows(kind);
        }
        if !matches!(kind, Kind::Hold | Kind::Both) && maker.chance(50) {
            maker.settle();
        }
    }
    maker.end();
    maker.story.name = format!("history {seed}");
    History {
        story: maker.story,
        kinds: maker.kinds,
    }
}

impl Maker {
    fn new(seed: u64, real: bool) -> Self {
        let mut maker = Self {
            dice: seed ^ 0x5eed_0b0b_cafe_f00d,
            story: Scenario {
                name: String::new(),
                family: match real {
                    true => "random history of Rig".to_owned(),
                    false => "random history".to_owned(),
                },
                exchanges: BTreeMap::new(),
                steps: Vec::new(),
                grants: Vec::new(),
                rewrites: false,
                tests: vec![Gate::Exchanges],
            },
            kinds: Vec::new(),
            dids: 0,
            minds: Vec::new(),
            machines: BTreeMap::new(),
            views: Vec::new(),
            companion: None,
            open: Vec::new(),
            quiet: false,
            number: 0,
            real,
            near: None,
        };
        maker.start("laptop", "notes", false);
        maker.start("server", "deploy", true);
        let three = maker.chance(60);
        if three {
            maker.start("tablet", "files", false);
        }
        maker.agent("server", "b");
        maker.agent("laptop", "a");
        if maker.chance(50) {
            maker.agent("server", "c");
        }
        if three && maker.chance(40) {
            maker.agent("tablet", "d");
        }
        for (node, name) in PERSON {
            maker.look(node, name);
        }
        maker.settle();
        if real && maker.chance(15) {
            maker.take(Kind::Fails);
        }
        maker
    }

    /// What another machine sent often still waits as the session dies, and as it goes
    /// on without the links or the machine is taken out. By luck alone it seldom does.
    fn follows(&mut self, kind: Kind) -> Option<Kind> {
        // A message waits only while a write runs.
        if matches!(kind, Kind::Hold | Kind::Both) && self.real && self.chance(45) {
            let held = |mind: &Mind| !mind.held.is_empty();
            let views = self.windows(held).into_iter();
            let mut views = views.filter_map(|at| self.views.get(at));
            let others = views.any(|view| {
                let to = self.minds.get(view.agent);
                to.is_some_and(|mind| mind.at.node != view.node)
            });
            return others.then_some(Kind::Queue);
        }
        let waits = self.minds.iter().position(|mind| mind.others);
        let near = waits.filter(|_| self.real)?;
        let down = self.minds.get(near).is_some_and(|mind| {
            let machine = self.machines.get(&mind.at.node);
            machine.is_some_and(|machine| machine.down)
        });
        let next = match kind {
            Kind::Queue if !down && self.chance(60) => vec![Kind::Crash, Kind::Power],
            Kind::Crash | Kind::Power if down && self.chance(75) => {
                vec![Kind::Sealed, Kind::Sealed, Kind::Apart, Kind::Unpair]
            }
            // Then a session that looks who was taken out has something to find.
            Kind::Unpair if down && self.chance(60) => vec![Kind::Apart, Kind::Sealed],
            Kind::Sealed if down && self.chance(40) => {
                vec![Kind::Unpair, Kind::Apart, Kind::Restart]
            }
            _ => return None,
        };
        self.near = Some(near);
        self.pick(next)
    }

    fn roll(&mut self, sides: u64) -> u64 {
        crate::stories::next(&mut self.dice) % sides.max(1)
    }

    fn chance(&mut self, percent: u64) -> bool {
        self.roll(100) < percent
    }

    fn pick<T>(&mut self, all: Vec<T>) -> Option<T> {
        let sides = u64::try_from(all.len()).ok().filter(|len| *len > 0)?;
        let at = usize::try_from(self.roll(sides)).ok()?;
        all.into_iter().nth(at)
    }

    fn act(&mut self, action: Action) {
        self.story.steps.push(Step::Do(action));
        self.dids += 1;
        self.quiet = false;
    }

    /// The same, as the action of a transition.
    fn does(&mut self, kind: Kind, action: Action) {
        self.kinds.push((kind, self.dids));
        self.act(action);
    }

    fn settle(&mut self) {
        if !self.quiet {
            self.story.steps.push(Step::Settle);
            self.quiet = true;
        }
    }

    fn start(&mut self, node: &str, tool: &str, headless: bool) {
        self.act(Action::StartNode {
            node: node.to_owned(),
            plugins: vec![tool.to_owned()],
            headless,
        });
        self.machines.insert(node.to_owned(), Machine::default());
    }

    fn tool_at(node: &str) -> &'static str {
        match node {
            "laptop" => "notes",
            "tablet" => "files",
            _ => "deploy",
        }
    }

    fn agent(&mut self, node: &str, name: &str) -> usize {
        let at = AgentRef::new(node, name);
        self.act(Action::AddAgent { agent: at.clone() });
        self.enter(at)
    }

    fn enter(&mut self, at: AgentRef) -> usize {
        let tool = Self::tool_at(&at.node).to_owned();
        self.story.grants.push(Grant {
            agent: at.clone(),
            tool: tool.clone(),
        });
        self.minds.push(Mind {
            at: at.clone(),
            tool,
            held: Vec::new(),
            waits: false,
            others: false,
            said: Vec::new(),
        });
        let mind = self.minds.len() - 1;
        self.open_at(&at.node, &format!("at {}", at.name), mind);
        mind
    }

    fn open_at(&mut self, node: &str, name: &str, agent: usize) {
        let Some(at) = self.minds.get(agent).map(|mind| mind.at.clone()) else {
            return;
        };
        self.act(Action::OpenSurface {
            surface: name.to_owned(),
            node: node.to_owned(),
        });
        self.act(Action::Watch {
            surface: name.to_owned(),
            agent: at,
        });
        self.views.push(View {
            name: name.to_owned(),
            node: node.to_owned(),
            agent,
            last: None,
        });
    }

    /// The person's own window at `node` opens, if the machine is there.
    fn look(&mut self, node: &str, name: &str) {
        let here = self.views.iter().any(|view| view.name == name);
        if here || !self.machines.contains_key(node) {
            return;
        }
        let all = self.minds.iter().enumerate();
        let all = all.filter(|(_, mind)| self.linked(node, &mind.at.node));
        let all = all.map(|(at, _)| at).collect();
        // The sample opens no window on what it does not reach.
        let agent = match (self.pick(all), self.real) {
            (Some(agent), _) => agent,
            (None, true) => 0,
            (None, false) => return,
        };
        self.open_at(node, name, agent);
    }

    /// What `node` has of windows opens again.
    fn reopen(&mut self, node: &str) {
        let minds = self.minds.iter().enumerate();
        let own = minds.filter(|(_, mind)| mind.at.node == node);
        let own: Vec<(usize, String)> = own
            .map(|(at, mind)| (at, format!("at {}", mind.at.name)))
            .collect();
        for (agent, name) in own {
            if !self.views.iter().any(|view| view.name == name) {
                self.open_at(node, &name, agent);
            }
        }
        for (at, name) in PERSON.iter().filter(|(at, _)| *at == node) {
            self.look(at, name);
        }
    }

    fn is_up(&self, node: &str) -> bool {
        self.machines.get(node).is_some_and(|it| !it.down)
    }

    /// Whether a window at `from` reaches the agents of `to`.
    fn linked(&self, from: &str, to: &str) -> bool {
        let good = |node: &str| {
            let machine = self.machines.get(node);
            machine.is_some_and(|it| !it.down && !it.cut && !it.removed) && !separate(node)
        };
        from == to && self.is_up(from) || from != to && good(from) && good(to)
    }

    fn reaches(&self, view: &View) -> bool {
        self.minds
            .get(view.agent)
            .is_some_and(|mind| self.linked(&view.node, &mind.at.node))
    }

    /// The windows that reach an agent for which `fits` is so.
    fn windows(&self, fits: impl Fn(&Mind) -> bool) -> Vec<usize> {
        let views = self.views.iter().enumerate();
        let removed = |node: &str| self.machines.get(node).is_some_and(|it| it.removed);
        let good = views.filter(|(_, view)| {
            self.reaches(view)
                && !removed(&view.node)
                && self.minds.get(view.agent).is_some_and(&fits)
        });
        good.map(|(at, _)| at).collect()
    }

    /// The agents of machines that run for which `fits` is so.
    fn agents(&self, fits: impl Fn(&Mind) -> bool) -> Vec<usize> {
        let minds = self.minds.iter().enumerate();
        let good = minds.filter(|(_, mind)| {
            let machine = self.machines.get(&mind.at.node);
            machine.is_some_and(|it| !it.down && !it.removed) && fits(mind)
        });
        good.map(|(at, _)| at).collect()
    }

    fn nodes(&self, fits: impl Fn(&str, &Machine) -> bool) -> Vec<String> {
        let all = self.machines.iter();
        let all = all.filter(|(name, machine)| fits(name, machine));
        all.map(|(name, _)| name.clone()).collect()
    }

    /// Whether an agent is at `node`. A machine with none has nothing that could end.
    fn lives(&self, node: &str) -> bool {
        self.minds.iter().any(|mind| mind.at.node == node)
    }

    /// The windows of machines that can be taken out, on an agent of another.
    fn takeouts(&self) -> Vec<usize> {
        let all = self.windows(|_| true).into_iter();
        let good = all.filter(|at| {
            let view = self.views.get(*at);
            view.is_some_and(|view| {
                let to = self.minds.get(view.agent);
                view.node != "server" && to.is_some_and(|mind| mind.at.node != view.node)
            })
        });
        good.collect()
    }

    /// The agents of machines that are down.
    fn stopped(&self) -> Vec<usize> {
        let minds = self.minds.iter().enumerate();
        let down = minds.filter(|(_, mind)| {
            !separate(&mind.at.node) && self.machines.get(&mind.at.node).is_some_and(|it| it.down)
        });
        down.map(|(at, _)| at).collect()
    }

    /// The person's windows that can be closed and opened again.
    fn openable(&self) -> Vec<usize> {
        let own = self.views.iter().enumerate();
        let own = own
            .filter(|(_, view)| !view.name.starts_with("at ") && (self.real || self.reaches(view)));
        own.map(|(at, _)| at).collect()
    }

    fn retries(&self) -> Vec<usize> {
        let all = self.windows(|_| true).into_iter();
        all.filter(|at| self.views.get(*at).is_some_and(|view| view.last.is_some()))
            .collect()
    }

    fn can(&self, kind: Kind) -> bool {
        if kind.is_real() && !self.real {
            return false;
        }
        let rests = |mind: &Mind| mind.held.is_empty() && !mind.waits;
        let keeps = |mind: &Mind| rests(mind) && !mind.said.is_empty();
        let whole = |name: &str, machine: &Machine| !separate(name) && !machine.removed;
        let removable = |name: &str| name != "server" && !separate(name);
        match kind {
            Kind::Type
            | Kind::Write
            | Kind::Lost
            | Kind::Hold
            | Kind::Both
            | Kind::Fails
            | Kind::Long => !self.windows(rests).is_empty(),
            Kind::Steer | Kind::Queue | Kind::Stop => {
                !self.windows(|mind| !mind.held.is_empty()).is_empty()
            }
            Kind::Retry => !self.retries().is_empty(),
            Kind::Release => self.minds.iter().any(|mind| !mind.held.is_empty()),
            Kind::Report => !self.agents(rests).is_empty(),
            Kind::Compact | Kind::Rewind => !self.agents(keeps).is_empty(),
            Kind::Fork => {
                let whose = |mind: &Mind| keeps(mind) && !separate(&mind.at.node);
                let made = self.minds.iter().any(|mind| mind.at.name == "f");
                !made && !self.agents(whose).is_empty()
            }
            Kind::Cut => !self.nodes(|name, it| whole(name, it) && !it.cut).is_empty(),
            Kind::Heal => !self.nodes(|_, it| it.cut).is_empty(),
            Kind::Crash | Kind::Power => !self
                .nodes(|name, it| !it.down && self.lives(name))
                .is_empty(),
            Kind::Restart => !self.nodes(|_, it| it.down).is_empty(),
            Kind::Unpair => {
                let fits = |name: &str, it: &Machine| removable(name) && !it.removed && !it.down;
                !self.nodes(fits).is_empty()
            }
            Kind::Takeout => !self.takeouts().is_empty(),
            Kind::Apart | Kind::Sealed => !self.stopped().is_empty(),
            Kind::Pair => !self.nodes(|_, it| it.removed).is_empty(),
            Kind::Turn => self.turns().next().is_some(),
            Kind::Reopen => !self.openable().is_empty(),
            Kind::Companion => self.partners().next().is_some(),
            Kind::Say => self.companion.is_some_and(|agent| {
                let minds = self.minds.get(agent);
                minds.is_some_and(|mind| self.linked("laptop", &mind.at.node))
            }),
            Kind::Second => !self.machines.keys().any(|name| separate(name)),
            Kind::Door => {
                let other = self.machines.iter().find(|(name, _)| separate(name));
                other.is_some_and(|(_, it)| !it.down)
                    && self.is_up("server")
                    && self.views.iter().any(|view| {
                        !view.name.starts_with("at ") && self.linked(&view.node, "server")
                    })
            }
        }
    }

    /// The person's windows that can turn, each with an agent they reach.
    fn turns(&self) -> impl Iterator<Item = (usize, usize)> {
        let views = self.views.iter().enumerate();
        let own = views.filter(|(_, view)| !view.name.starts_with("at "));
        own.flat_map(move |(at, view)| {
            let minds = self.minds.iter().enumerate();
            let other = minds.filter(|(agent, mind)| {
                *agent != view.agent
                    && !separate(&mind.at.node)
                    && self.linked(&view.node, &mind.at.node)
            });
            other.map(move |(agent, _)| (at, agent))
        })
    }

    fn partners(&self) -> impl Iterator<Item = usize> {
        let minds = self.minds.iter().enumerate();
        let good = minds.filter(|(agent, mind)| {
            Some(*agent) != self.companion
                && !separate(&mind.at.node)
                && self.linked("laptop", &mind.at.node)
        });
        let good: Vec<usize> = good.map(|(agent, _)| agent).collect();
        good.into_iter()
    }

    fn choose(&mut self) -> Kind {
        let all = Kind::ALL.iter().filter(|kind| self.can(**kind));
        let all: Vec<Kind> = all
            .flat_map(|kind| (0..kind.weight()).map(|_| *kind))
            .collect();
        self.pick(all).unwrap_or(Kind::Type)
    }

    /// A new exchange, with what the model calls and how many words it then says.
    fn exchange(&mut self, calls: Vec<Call>, words: usize, pad: usize) -> String {
        self.number += 1;
        let id = format!("x{}", self.number);
        let said = Exchange {
            calls,
            words,
            pad,
            ..Exchange::default()
        };
        self.story.exchanges.insert(id.clone(), said);
        id
    }

    fn call(&mut self, agent: usize) -> Call {
        let tool = self.minds.get(agent).map(|mind| mind.tool.clone());
        // Some providers give every call this id.
        let id = self.chance(20).then(|| "call_0".to_owned());
        Call {
            op: format!("op {}", self.number + 1),
            tool: tool.unwrap_or_default(),
            id,
            ..Call::default()
        }
    }

    /// Something was said to `agent`, which takes what waited along.
    fn said(&mut self, agent: usize, id: &str) {
        if let Some(mind) = self.minds.get_mut(agent) {
            mind.said.push(id.to_owned());
            mind.waits &= !mind.held.is_empty();
            mind.others &= mind.waits;
        }
    }

    fn types(&mut self, kind: Kind, view: usize, id: &str, queue: bool) {
        let Some(at) = self.views.get_mut(view) else {
            return;
        };
        let (agent, surface, text) = (at.agent, at.name.clone(), id.to_owned());
        at.last = Some(text.clone());
        self.does(
            kind,
            match queue {
                true => Action::Queue { surface, text },
                false => Action::Type { surface, text },
            },
        );
        self.said(agent, id);
    }

    fn whose(&self, view: usize) -> usize {
        self.views.get(view).map_or(0, |view| view.agent)
    }

    fn take(&mut self, kind: Kind) {
        let rests = |mind: &Mind| mind.held.is_empty() && !mind.waits;
        let keeps = |mind: &Mind| rests(mind) && !mind.said.is_empty();
        let held = |mind: &Mind| !mind.held.is_empty();
        match kind {
            Kind::Type | Kind::Write | Kind::Lost => {
                // Its words are asked for only where nothing can take its turn over.
                let waits = kind == Kind::Lost || self.chance(60);
                if waits {
                    self.settle();
                }
                let all = self.windows(rests);
                let Some(view) = self.pick(all) else { return };
                let mut calls = Vec::new();
                if kind != Kind::Type {
                    calls.push(self.call(self.whose(view)));
                }
                if kind == Kind::Lost {
                    let fault = match self.chance(50) {
                        true => Fault::LoseBefore,
                        false => Fault::LoseAfter,
                    };
                    let first = calls.first().cloned().unwrap_or_default();
                    let op = first.op.clone();
                    self.story.steps.push(Step::Arm { op, fault });
                    calls.push(Call {
                        same: Some(format!("x{}.0", self.number + 1)),
                        unsure: true,
                        ..first
                    });
                }
                let id = self.exchange(calls, usize::from(waits), 0);
                self.types(kind, view, &id, false);
                if waits {
                    self.settle();
                }
            }
            Kind::Long => {
                self.settle();
                let all = self.windows(rests);
                let Some(view) = self.pick(all) else { return };
                let (turns, pad) = match self.roll(3) {
                    0 => (1, 9_000),
                    1 => (14, 0),
                    _ => (5, 600),
                };
                for _ in 0..turns {
                    let id = self.exchange(Vec::new(), 1, pad);
                    self.types(kind, view, &id, false);
                    self.settle();
                }
            }
            Kind::Hold | Kind::Both => {
                self.settle();
                let all = self.windows(rests);
                let Some(view) = self.pick(all) else { return };
                let agent = self.whose(view);
                let count = match kind {
                    Kind::Both => 2 + self.roll(2),
                    _ => 1,
                };
                let goes_on = self.roll(count);
                let (mut calls, mut held) = (Vec::new(), Vec::new());
                for at in 0..count {
                    let mut call = self.call(agent);
                    if kind == Kind::Both {
                        // One provider gives the calls of a reply ids of their own.
                        call.id = None;
                        call.op = format!("{} part {at}", call.op);
                    }
                    let op = call.op.clone();
                    let fault = match self.roll(6) {
                        _ if at == goes_on && self.chance(50) => Some(Fault::HoldBefore),
                        _ if at == goes_on => Some(Fault::HoldAfter),
                        0 => Some(Fault::HoldBefore),
                        1 | 2 => Some(Fault::Fails),
                        3 => Some(Fault::LoseBefore),
                        4 => Some(Fault::LoseAfter),
                        _ => None,
                    };
                    if let Some(fault) = fault {
                        let op = op.clone();
                        self.story.steps.push(Step::Arm { op, fault });
                    }
                    if matches!(fault, Some(Fault::HoldBefore | Fault::HoldAfter)) {
                        held.push(op);
                    }
                    calls.push(call);
                }
                let id = self.exchange(calls, 0, 0);
                if let Some(said) = self.story.exchanges.get_mut(&id) {
                    said.together = kind == Kind::Both;
                }
                self.types(kind, view, &id, false);
                for op in &held {
                    let op = op.clone();
                    self.story.steps.push(Step::Wait(Until::Arrived { op }));
                }
                self.open.extend(held.iter().cloned());
                if let Some(mind) = self.minds.get_mut(agent) {
                    mind.held = held;
                }
            }
            Kind::Fails => {
                let all = self.windows(rests);
                let Some(view) = self.pick(all) else { return };
                let id = self.exchange(Vec::new(), 0, 0);
                if let Some(said) = self.story.exchanges.get_mut(&id) {
                    said.fails = true;
                }
                self.types(kind, view, &id, false);
                // It is given back, so it is not among what was said.
                let agent = self.whose(view);
                if let Some(mind) = self.minds.get_mut(agent) {
                    mind.said.retain(|said| *said != id);
                }
            }
            Kind::Steer | Kind::Queue => {
                let all = self.windows(held);
                // What is queued comes from another machine, if one has a window there.
                let others = all.iter().filter(|at| {
                    let view = self.views.get(**at);
                    view.is_some_and(|view| {
                        let to = self.minds.get(view.agent);
                        to.is_some_and(|mind| mind.at.node != view.node)
                    })
                });
                let others: Vec<usize> = others.copied().collect();
                let prefer = self.real && kind == Kind::Queue && !others.is_empty();
                let all = match prefer && self.chance(75) {
                    true => others,
                    false => all,
                };
                let Some(view) = self.pick(all) else { return };
                let id = self.exchange(Vec::new(), 0, 0);
                self.types(kind, view, &id, kind == Kind::Queue);
                let agent = self.whose(view);
                let from = self.views.get(view).map(|view| view.node.clone());
                if let Some(mind) = self.minds.get_mut(agent) {
                    mind.waits |= kind == Kind::Queue;
                    mind.others |= kind == Kind::Queue && from.as_ref() != Some(&mind.at.node);
                }
            }
            Kind::Stop => {
                let all = self.windows(held);
                let Some(view) = self.pick(all) else { return };
                let agent = self.whose(view);
                if let Some(view) = self.views.get(view) {
                    let surface = view.name.clone();
                    self.does(kind, Action::Stop { surface });
                }
                self.settle();
                if let Some(mind) = self.minds.get_mut(agent) {
                    mind.held.clear();
                }
            }
            Kind::Retry => {
                let all = self.retries();
                let Some(view) = self.pick(all).and_then(|at| self.views.get(at)) else {
                    return;
                };
                let (surface, text) = (view.name.clone(), view.last.clone().unwrap_or_default());
                self.does(kind, Action::Retry { surface, text });
            }
            Kind::Release => {
                let all = self.minds.iter_mut();
                let all: Vec<&mut Mind> = all.filter(|mind| !mind.held.is_empty()).collect();
                let (one, other) = (
                    crate::stories::next(&mut self.dice),
                    crate::stories::next(&mut self.dice),
                );
                let of = |dice: u64, len: usize| {
                    usize::try_from(dice % u64::try_from(len.max(1)).unwrap_or(1)).unwrap_or(0)
                };
                let at = of(one, all.len());
                let Some(mind) = all.into_iter().nth(at) else {
                    return;
                };
                let op = mind.held.remove(of(other, mind.held.len()));
                mind.waits &= !mind.held.is_empty();
                mind.others &= mind.waits;
                self.open.retain(|open| *open != op);
                // It is no action, so it counts with the one before it.
                self.kinds.push((kind, self.dids.saturating_sub(1)));
                self.story.steps.push(Step::Release { op });
                self.quiet = false;
            }
            Kind::Report => {
                let all = self.agents(rests);
                let Some(agent) = self.pick(all) else { return };
                let id = self.exchange(Vec::new(), 0, 0);
                if let Some(at) = self.minds.get(agent).map(|mind| mind.at.clone()) {
                    let text = id.clone();
                    self.does(kind, Action::Report { agent: at, text });
                }
                self.said(agent, &id);
            }
            Kind::Compact | Kind::Rewind | Kind::Fork => {
                self.settle();
                let fork = kind == Kind::Fork;
                let all = self.agents(|mind| keeps(mind) && !(fork && separate(&mind.at.node)));
                let Some(agent) = self.pick(all) else { return };
                self.changes(kind, agent);
                self.settle();
            }
            Kind::Cut | Kind::Heal => {
                let heal = kind == Kind::Heal;
                let all = self.nodes(|name, it| it.cut == heal && !separate(name) && !it.removed);
                let all = match heal {
                    true => self.nodes(|_, it| it.cut),
                    false => all,
                };
                let Some(node) = self.pick(all) else { return };
                if let Some(machine) = self.machines.get_mut(&node) {
                    machine.cut = !heal;
                }
                self.does(
                    kind,
                    match heal {
                        true => Action::Heal { node },
                        false => Action::Cut { node },
                    },
                );
            }
            Kind::Crash | Kind::Power => {
                let all = self.nodes(|name, it| !it.down && self.lives(name));
                let near = self.near.take().and_then(|at| self.minds.get(at));
                let near = near.map(|mind| mind.at.node.clone());
                let near = near.filter(|node| all.contains(node));
                let Some(node) = near.or_else(|| self.pick(all)) else {
                    return;
                };
                self.dies(kind, &node);
                // Both of its sessions end with a machine.
                let other = format!("{node}/2");
                if kind == Kind::Power && self.is_up(&other) {
                    self.dies(kind, &other);
                }
            }
            Kind::Restart => {
                let all = self.nodes(|_, it| it.down);
                let Some(node) = self.pick(all) else { return };
                self.restart(&node);
            }
            Kind::Unpair => {
                let fits = |name: &str, it: &Machine| {
                    name != "server" && !separate(name) && !it.removed && !it.down
                };
                let all = self.nodes(fits);
                let Some(node) = self.pick(all) else { return };
                if let Some(machine) = self.machines.get_mut(&node) {
                    machine.removed = true;
                }
                self.views.retain(|view| view.node != node);
                if node == "laptop" {
                    self.companion = None;
                }
                self.does(kind, Action::Unpair { node });
            }
            Kind::Takeout => {
                let all = self.takeouts();
                let Some(view) = self.pick(all) else { return };
                let Some((surface, node)) = self.views.get(view).map(|view| {
                    let (surface, node) = (view.name.clone(), view.node.clone());
                    (surface, node)
                }) else {
                    return;
                };
                let text = self.exchange(Vec::new(), 0, 0);
                if let Some(machine) = self.machines.get_mut(&node) {
                    machine.removed = true;
                }
                self.views.retain(|view| view.node != node);
                if node == "laptop" {
                    self.companion = None;
                }
                let act = Action::Takeout {
                    surface,
                    text,
                    node,
                };
                self.does(kind, act);
            }
            Kind::Apart | Kind::Sealed => {
                let all = self.stopped();
                let near = self.near.take().filter(|at| all.contains(at));
                let Some(agent) = near.or_else(|| self.pick(all)) else {
                    return;
                };
                let text = self.exchange(Vec::new(), 0, 0);
                let readable = kind == Kind::Apart;
                if let Some(at) = self.minds.get(agent).map(|mind| mind.at.clone()) {
                    let act = Action::Apart {
                        agent: at,
                        text,
                        readable,
                    };
                    self.does(kind, act);
                }
            }
            Kind::Pair => {
                let all = self.nodes(|_, it| it.removed);
                let Some(node) = self.pick(all) else { return };
                self.pairs(&node);
            }
            Kind::Turn => {
                let all = self.turns().collect();
                let Some((view, agent)) = self.pick(all) else {
                    return;
                };
                let at = self.minds.get(agent).map(|mind| mind.at.clone());
                if let (Some(view), Some(at)) = (self.views.get_mut(view), at) {
                    (view.agent, view.last) = (agent, None);
                    let surface = view.name.clone();
                    self.does(kind, Action::Watch { surface, agent: at });
                }
            }
            Kind::Reopen => {
                let own = self.openable();
                let Some(at) = self.pick(own) else { return };
                let view = self.views.remove(at);
                let surface = view.name.clone();
                self.does(kind, Action::CloseSurface { surface });
                self.open_at(&view.node, &view.name, view.agent);
            }
            Kind::Companion => {
                let all = self.partners().collect();
                let Some(agent) = self.pick(all) else { return };
                if let Some(at) = self.minds.get(agent).map(|mind| mind.at.clone()) {
                    self.companion = Some(agent);
                    self.does(kind, Action::Companion { agent: at });
                }
            }
            Kind::Say => {
                let Some(agent) = self.companion else { return };
                let free = self.minds.get(agent).is_some_and(rests);
                let waits = free && self.chance(60);
                if waits {
                    self.settle();
                }
                let id = self.exchange(Vec::new(), usize::from(waits), 0);
                let text = id.clone();
                self.does(kind, Action::Say { text });
                self.said(agent, &id);
                if waits {
                    self.settle();
                }
            }
            Kind::Second => {
                let node = "server/2";
                self.kinds.push((kind, self.dids));
                self.start(node, Self::tool_at(node), true);
                self.agent(node, "e");
                self.settle();
            }
            Kind::Door => {
                let all = self.views.iter().enumerate();
                let all = all.filter(|(_, view)| {
                    !view.name.starts_with("at ") && self.linked(&view.node, "server")
                });
                let all = all.map(|(at, _)| at).collect();
                let agent = self.minds.iter().position(|it| separate(&it.at.node));
                let (Some(view), Some(agent)) = (self.pick(all), agent) else {
                    return;
                };
                let before = self.whose(view);
                let whom = |agent: usize| self.minds.get(agent).map(|mind| mind.at.clone());
                let (Some(other), Some(old)) = (whom(agent), whom(before)) else {
                    return;
                };
                let Some(surface) = self.views.get(view).map(|view| view.name.clone()) else {
                    return;
                };
                let text = self.exchange(Vec::new(), 1, 0);
                self.act(Action::Watch {
                    surface: surface.clone(),
                    agent: other,
                });
                self.does(
                    kind,
                    Action::Type {
                        surface: surface.clone(),
                        text,
                    },
                );
                self.act(Action::Watch {
                    surface,
                    agent: old,
                });
            }
        }
    }

    /// The conversation of `agent`, which rests, is changed as a whole.
    fn changes(&mut self, kind: Kind, agent: usize) {
        let Some(mind) = self.minds.get(agent) else {
            return;
        };
        let (at, said) = (mind.at.clone(), mind.said.clone());
        match kind {
            Kind::Compact => {
                let text = self.exchange(Vec::new(), 0, 0);
                self.does(kind, Action::Compact { agent: at, text });
                if let Some(mind) = self.minds.get_mut(agent) {
                    mind.said.clear();
                }
                self.forgets(agent, &[]);
            }
            Kind::Rewind => {
                let sides = u64::try_from(said.len()).unwrap_or(1);
                let from = usize::try_from(self.roll(sides)).unwrap_or(0);
                let Some(text) = said.get(from).cloned() else {
                    return;
                };
                self.does(kind, Action::Rewind { agent: at, text });
                if let Some(mind) = self.minds.get_mut(agent) {
                    mind.said.truncate(from);
                }
                self.forgets(agent, said.get(from..).unwrap_or_default());
            }
            _ => {
                let fork = AgentRef::new(&at.node, "f");
                let to = fork.clone();
                let before = match self.chance(50) {
                    // There has to be something before it.
                    true => self.pick(said.into_iter().skip(1).collect()),
                    false => None,
                };
                let act = Action::Fork {
                    agent: at,
                    fork: to,
                    before,
                };
                self.does(kind, act);
                self.enter(fork);
            }
        }
    }

    /// What was taken back is not sent again.
    fn forgets(&mut self, agent: usize, gone: &[String]) {
        for view in self.views.iter_mut().filter(|view| view.agent == agent) {
            view.last = view.last.take().filter(|last| !gone.contains(last));
        }
    }

    fn dies(&mut self, kind: Kind, node: &str) {
        if let Some(machine) = self.machines.get_mut(node) {
            machine.down = true;
        }
        self.views.retain(|view| view.node != node);
        for mind in self.minds.iter_mut().filter(|mind| mind.at.node == node) {
            // What was on its way then may wait for the next message.
            mind.held.clear();
            mind.waits = true;
        }
        if node == "laptop" {
            self.companion = None;
        }
        let node = node.to_owned();
        self.does(
            kind,
            match kind {
                Kind::Power => Action::PowerCut { node },
                _ => Action::Crash { node },
            },
        );
    }

    fn restart(&mut self, node: &str) {
        if let Some(machine) = self.machines.get_mut(node) {
            machine.down = false;
        }
        let name = node.to_owned();
        self.does(Kind::Restart, Action::Restart { node: name });
        let removed = self.machines.get(node).is_some_and(|it| it.removed);
        if !removed {
            self.reopen(node);
        }
        self.wakes(node);
    }

    /// The agents of a machine that was down take what waited along with a
    /// message of their own machine. Until then nothing else is done to them.
    fn wakes(&mut self, node: &str) {
        if self.chance(40) {
            return;
        }
        self.settle();
        let views = self.views.iter().enumerate();
        let own = views.filter(|(_, view)| view.node == node && view.name.starts_with("at "));
        let own: Vec<usize> = own.map(|(at, _)| at).collect();
        for view in own {
            let agent = self.whose(view);
            if self.minds.get(agent).is_some_and(|mind| mind.waits) {
                let id = self.exchange(Vec::new(), 1, 0);
                self.types(Kind::Type, view, &id, false);
                self.settle();
            }
        }
    }

    fn pairs(&mut self, node: &str) {
        if let Some(machine) = self.machines.get_mut(node) {
            machine.removed = false;
        }
        let name = node.to_owned();
        self.does(Kind::Pair, Action::Pair { node: name });
        if self.is_up(node) {
            self.reopen(node);
        }
        // What waited there may be gone with the machine, or not.
        for mind in &mut self.minds {
            mind.waits |= mind.at.node == node && mind.held.is_empty();
        }
    }

    /// All is well again, and each agent is told one thing more.
    fn end(&mut self) {
        for node in self.nodes(|_, it| it.cut) {
            if let Some(machine) = self.machines.get_mut(&node) {
                machine.cut = false;
            }
            self.does(Kind::Heal, Action::Heal { node });
        }
        for node in self.nodes(|_, it| it.down) {
            self.restart(&node);
        }
        for node in self.nodes(|_, it| it.removed) {
            self.pairs(&node);
        }
        for op in std::mem::take(&mut self.open) {
            self.story.steps.push(Step::Release { op });
            self.quiet = false;
        }
        for mind in &mut self.minds {
            mind.held.clear();
        }
        self.settle();
        let views = self.views.iter().enumerate();
        let own = views.filter(|(_, view)| view.name.starts_with("at "));
        let own: Vec<usize> = own.map(|(at, _)| at).collect();
        for view in own {
            let id = self.exchange(Vec::new(), 1, 0);
            self.types(Kind::Type, view, &id, false);
            self.settle();
        }
    }
}

/// What a judgement found, with what differs from one history to the next taken
/// out. Two failures with a line of it in common are taken for the same.
pub fn signature(judged: &Judgement) -> BTreeSet<String> {
    let findings = judged.findings.iter();
    let plain = findings.map(|finding| {
        let words = finding.what.split_whitespace().map(|word| {
            let numbered = word.chars().any(|it| it.is_ascii_digit());
            match numbered {
                true => "#",
                false => word,
            }
        });
        let words: Vec<&str> = words.collect();
        format!("{:?}: {}", finding.gate, words.join(" "))
    });
    plain.collect()
}

/// Whether a line of a [`signature`] is one of three faults of f18e58747 that were
/// found before the measured histories, each by its own words. Only for runs on that
/// version: on any later one they are faults like all others.
pub fn is_known(line: &str) -> bool {
    let known = [
        "its model failed, and it is gone",
        "{it had ended, and then its machine died}",
        "{it went on in the background, and then its machine died}",
    ];
    known.iter().any(|words| line.contains(words))
}

/// The shortest history that `fails` still, found by leaving steps out, in at most
/// `tries` runs. The start of machines and agents stays.
pub fn shrink(
    story: &Scenario,
    mut fails: impl FnMut(&Scenario) -> bool,
    mut tries: usize,
) -> Scenario {
    let fixed = |step: &Step| {
        matches!(
            step,
            Step::Do(Action::StartNode { .. } | Action::AddAgent { .. } | Action::Fork { .. })
        )
    };
    let mut best = story.clone();
    let mut size = best.steps.len().div_ceil(2);
    while size > 0 && tries > 0 {
        let (mut at, mut shorter) = (0, false);
        while at < best.steps.len() && tries > 0 {
            let cut = at..(at + size).min(best.steps.len());
            let mut less = best.clone();
            let mut place = 0;
            less.steps.retain(|step| {
                let inside = cut.contains(&place);
                place += 1;
                !inside || fixed(step)
            });
            if less.steps.len() == best.steps.len() {
                at += size;
                continue;
            }
            tries -= 1;
            if fails(&less) {
                best = less;
                shorter = true;
            } else {
                at += size;
            }
        }
        if !(shorter && size == 1) {
            size /= 2;
        }
    }
    let used = serde_json::to_string(&best.steps).unwrap_or_default();
    best.exchanges
        .retain(|id, _| used.contains(&format!("\"{id}\"")));
    best
}
