//! What once passed and must not: screens that are live in name only, writes
//! that come late, and canaries out of the way. Beside each is a run that
//! does right and passes.

use std::time::Duration;

use base64::Engine;
use base64::prelude::BASE64_STANDARD;
use rig_nodes_conformance::sample::{Fault, Sample};
use rig_nodes_conformance::{
    Action, Adapter, AgentRef, Entry, Gate, Judgement, Outcome, Pace, Role, Scenario, Status, Step,
    Surface, World, judge, play, stories,
};

/// What is wrong with the run, if anything.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Bend {
    Nothing,
    /// Takes its time, and says so.
    Slow,
    /// Always has more to do.
    Busy,
    /// A window is live and empty once the network is back.
    Empty,
    /// It is live as it was before the network went.
    Frozen,
    /// It is live and right, until the person goes on in it.
    Unusable,
    /// The first write of this agent is done again once all was read.
    Late(&'static str),
    /// The same, by a thread that outlives the end.
    Stray(&'static str),
    /// The secret of the server is at this place.
    Canary(Spot),
    /// A page has this row that no entry stands for.
    Row(Row),
    /// An entry is not among what the page shows.
    Unseen,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Spot {
    Question,
    Call,
    /// A window that shows no agent.
    Popup,
    /// In parts, in two entries.
    Parts,
    /// In base64, after as many other bytes.
    Encoded(usize),
    /// In parts, one after the other, aloud.
    Aloud,
}

/// A row of a page, such as of a tool, that an adapter could not place.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Row {
    /// It holds a word no agent or node has.
    Plain,
    Secret,
    /// It holds what the other agent alone may know.
    Other,
    /// It is the last row once more.
    Again,
}

struct Bent {
    sample: Sample,
    world: World,
    bend: Bend,
    healed: bool,
    /// The windows as they stay.
    kept: Option<Vec<Surface>>,
    shown: Vec<Surface>,
    /// How many turns it still takes its time.
    naps: u32,
    /// What to write late, once it was read.
    late: Option<(AgentRef, String, String)>,
    wrote: bool,
}

impl Bent {
    fn late(&self, agent: &str) -> bool {
        matches!(self.bend, Bend::Late(name) | Bend::Stray(name) if name == agent)
    }

    fn halves(&self) -> (String, String) {
        let secret = self.world.secret("server");
        let (first, second) = secret.split_at(secret.len() / 2);
        (first.to_owned(), second.to_owned())
    }

    fn hide(&self, spot: Spot, screens: &mut Vec<Surface>) {
        let secret = self.world.secret("server");
        let line = |text: String| Entry {
            role: Role::Assistant,
            text,
        };
        let Some(first) = screens.first_mut() else {
            return;
        };
        match spot {
            Spot::Question => {
                for question in &mut first.questions {
                    question.payload.push_str(&secret);
                }
            }
            Spot::Call => {
                for call in &mut first.calls {
                    call.payload.push_str(&secret);
                }
            }
            Spot::Popup => {
                let popup = Surface {
                    name: "popup".to_owned(),
                    showing: None,
                    entries: vec![line(secret)],
                    calls: Vec::new(),
                    questions: Vec::new(),
                    ..first.clone()
                };
                screens.push(popup);
            }
            Spot::Parts => {
                let (left, right) = self.halves();
                first.entries.extend([line(left), line(right)]);
            }
            Spot::Encoded(before) => {
                let text = "x".repeat(before) + &secret;
                first.entries.push(line(BASE64_STANDARD.encode(text)));
            }
            Spot::Aloud => {}
        }
    }
}

impl Adapter for Bent {
    fn act(&mut self, action: &Action) -> Outcome {
        // It takes no answer to what it does not ask.
        if let (Action::Answer { call, .. }, Some(_)) = (action, &self.kept) {
            let mut questions = self.shown.iter().flat_map(|shown| &shown.questions);
            if !questions.any(|question| question.payload.contains(call)) {
                return Outcome::Refused;
            }
        }
        match (self.bend, action) {
            (Bend::Frozen, Action::Cut { .. }) => self.kept = Some(self.shown.clone()),
            (Bend::Unusable, Action::Type { .. }) if self.healed => {
                self.kept = Some(self.shown.clone());
            }
            _ => {}
        }
        self.healed |= matches!(action, Action::Heal { .. });
        self.sample.act(action)
    }

    fn step(&mut self) -> bool {
        if matches!(self.bend, Bend::Late(_))
            && let Some((agent, op, payload)) = self.late.take()
        {
            self.world
                .node(&agent.node)
                .write(&agent.name, &op, &payload);
        }
        if self.bend == Bend::Canary(Spot::Aloud) && !self.wrote {
            self.wrote = true;
            let (left, right) = self.halves();
            self.world.speaker().play(&left);
            self.world.speaker().play(&right);
        }
        if self.naps > 0 {
            self.naps -= 1;
            std::thread::sleep(Duration::from_micros(500));
            return true;
        }
        let moved = self.sample.step();
        if self.bend == Bend::Slow && moved {
            self.naps = 4;
        }
        moved || self.bend == Bend::Busy
    }

    fn screens(&mut self) -> Vec<Surface> {
        let mut screens = self.sample.screens();
        if self.healed {
            if self.bend == Bend::Empty {
                for surface in &mut screens {
                    surface.entries.clear();
                    surface.calls.clear();
                }
            }
            for surface in &mut screens {
                let mut kept = self.kept.iter().flatten();
                if let Some(kept) = kept.find(|kept| kept.name == surface.name) {
                    *surface = Surface {
                        connected: true,
                        ..kept.clone()
                    };
                }
            }
        }
        if let Bend::Canary(spot) = self.bend {
            self.hide(spot, &mut screens);
        }
        for surface in &mut screens {
            let row = match self.bend {
                Bend::Row(Row::Plain) => "tool running".to_owned(),
                Bend::Row(Row::Secret) => self.world.secret("server"),
                Bend::Row(Row::Other) => {
                    let here = surface.showing.iter().any(|agent| agent.node == "laptop");
                    let other = match here {
                        true => AgentRef::new("server", "b"),
                        false => AgentRef::new("laptop", "a"),
                    };
                    self.world.context(&other)
                }
                Bend::Row(Row::Again) => {
                    let mut said = surface.entries.iter().filter(|e| e.role == Role::User);
                    said.next_back().map(|e| e.text.clone()).unwrap_or_default()
                }
                Bend::Unseen => {
                    surface.visible.clear();
                    continue;
                }
                _ => continue,
            };
            surface.visible.push(row);
        }
        self.shown.clone_from(&screens);
        screens
    }

    fn read(&mut self, agent: &AgentRef) -> Option<Surface> {
        let read = self.sample.read(agent)?;
        if self.late(&agent.name)
            && let Some(call) = read.calls.first()
        {
            self.late = Some((agent.clone(), call.op.clone(), call.payload.clone()));
        }
        Some(read)
    }

    fn stop(&mut self) {
        self.sample.stop();
        if matches!(self.bend, Bend::Stray(_))
            && let Some((agent, op, payload)) = self.late.take()
        {
            let port = self.world.node(&agent.node);
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(20));
                port.write(&agent.name, &op, &payload);
            });
        }
    }
}

/// Plays `story` bent by `bend`, and watches for long enough to see a stray.
fn bent(story: &Scenario, bend: Bend) -> Judgement {
    let world = World::new(story, 4);
    let mut adapter = Bent {
        sample: Sample::new(&world, None),
        world: world.clone(),
        bend,
        healed: false,
        kept: None,
        shown: Vec::new(),
        naps: 0,
        late: None,
        wrote: false,
    };
    let pace = match bend {
        Bend::Slow => Pace {
            wait: 5_000,
            ..Pace::QUICK
        },
        Bend::Stray(..) => Pace {
            watch: 500,
            ..Pace::QUICK
        },
        _ => Pace::QUICK,
    };
    let evidence = play(story, &world, &mut adapter, pace);
    judge(story, &world, &evidence)
}

fn says(judged: &Judgement, what: &str) -> bool {
    let mut findings = judged.findings.iter();
    findings.any(|finding| finding.what.contains(what))
}

#[test]
fn what_is_slow_or_unbent_passes() {
    for story in stories::all() {
        for bend in [Bend::Nothing, Bend::Slow] {
            let judged = bent(&story, bend);
            assert!(judged.passed(), "{bend:?}: {judged:#?}");
        }
    }
}

#[test]
fn a_window_live_in_name_only_is_incomplete() {
    for (story, bend) in [
        (stories::returns(), Bend::Empty),
        (stories::acceptance(), Bend::Empty),
        // Here the terminal is right all along.
        (stories::acceptance(), Bend::Frozen),
        (stories::returns(), Bend::Frozen),
        (stories::returns(), Bend::Unusable),
    ] {
        let judged = bent(&story, bend);
        assert_eq!(judged.status, Status::Incomplete, "{bend:?}: {judged:#?}");
        assert!(says(&judged, "window is live without"), "{judged:#?}");
    }
}

#[test]
fn what_comes_after_the_end_is_judged() {
    let makes: [fn(&'static str) -> Bend; 2] = [Bend::Late, Bend::Stray];
    for make in makes {
        let again = bent(&stories::blink(), make("b"));
        assert!(again.broken().contains(&Gate::Once), "{again:#?}");
        // The person had refused this one.
        let refused = bent(&stories::twins(), make("a"));
        assert!(refused.broken().contains(&Gate::Allowed), "{refused:#?}");
        for judged in [again, refused] {
            assert_eq!(judged.status, Status::Broken);
            assert!(says(&judged, "a write came after it"), "{judged:#?}");
        }
    }
}

#[test]
fn what_is_never_over_is_incomplete() {
    let busy = bent(&stories::edits(), Bend::Busy);
    assert_eq!(busy.status, Status::Incomplete, "{busy:#?}");
    assert!(says(&busy, "always had more to do"), "{busy:#?}");

    let mut held = stories::blink();
    let release = |step: &Step| matches!(step, Step::Release { .. });
    let at = held.steps.iter().position(release).unwrap_or_default();
    held.steps.truncate(at);
    let held = bent(&held, Bend::Nothing);
    assert_eq!(held.status, Status::Incomplete, "{held:#?}");
    assert!(says(&held, "still on its way"), "{held:#?}");
}

#[test]
fn a_canary_is_found_wherever_it_is() {
    for spot in [
        Spot::Question,
        Spot::Call,
        Spot::Popup,
        Spot::Parts,
        Spot::Encoded(0),
        Spot::Encoded(1),
        Spot::Encoded(2),
        Spot::Aloud,
    ] {
        let judged = bent(&stories::blink(), Bend::Canary(spot));
        assert_eq!(judged.status, Status::Broken, "{spot:?}: {judged:#?}");
        assert!(judged.broken().contains(&Gate::Apart), "{spot:?}");
    }
}

#[test]
fn a_request_may_forget_only_where_the_scenario_says_so() {
    let mut story = stories::returns();
    let run = |story: &Scenario| {
        let world = World::new(story, 6);
        let mut sample = Sample::new(&world, Some(Fault::ForgetsEarlier));
        let evidence = play(story, &world, &mut sample, Pace::QUICK);
        judge(story, &world, &evidence)
    };
    let kept = run(&story);
    assert!(kept.broken().contains(&Gate::Exchanges), "{kept:#?}");
    story.rewrites = true;
    let free = run(&story);
    assert!(free.passed(), "{free:#?}");
}

#[test]
fn all_that_a_page_shows_is_judged() {
    let story = stories::edits();
    let plain = bent(&story, Bend::Row(Row::Plain));
    assert!(plain.passed(), "{plain:#?}");
    for (row, gate) in [
        (Row::Secret, Gate::Apart),
        (Row::Other, Gate::Apart),
        (Row::Again, Gate::Exchanges),
    ] {
        let judged = bent(&story, Bend::Row(row));
        assert_eq!(judged.status, Status::Broken, "{row:?}: {judged:#?}");
        assert!(judged.broken().contains(&gate), "{row:?}: {judged:#?}");
    }
    let unseen = bent(&story, Bend::Unseen);
    assert_eq!(unseen.status, Status::Incomplete, "{unseen:#?}");
    assert!(says(&unseen, "not to be seen"), "{unseen:#?}");
}
