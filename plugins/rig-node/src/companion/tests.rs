use std::sync::atomic::AtomicUsize;

use rig_harness::rig_core::Model;
use rig_harness::rig_core::completion::Message;
use rig_harness::rig_core::test_utils::{MockError, MockRuntime, MockScript, MockStreamEvent};
use rig_harness_test_support::{
    MemoryStore, app_on, first_agent, hold_turn_calls, reply, scratch_home,
};
use rig_nodes::{Grant, Grants, Node as Endpoint, Pending};

use super::*;
use crate::tests::{Running, Runs, need};

/// A session of its own, with its machine's end of the links.
struct Machine {
    running: Running,
    endpoint: Endpoint,
    agent: Entity,
    target: Target,
}

fn machine(answers: &[&str]) -> Machine {
    machine_with(Model::from_stream_turns(
        answers.iter().map(|text| reply(text)),
    ))
}

fn machine_with(model: Model<MockScript, MockRuntime>) -> Machine {
    let mut running = Running::start(&MemoryStore::default(), &model, &Runs::default());
    let endpoint = running.runtime.block_on(Endpoint::loopback());
    let endpoint = need(endpoint.ok(), "no endpoint");
    running.called(&endpoint.id());
    let world = running.app.world_mut();
    let agent = need(first_agent(world), "no agent");
    let target = Target {
        node: endpoint.id(),
        session: "session".to_owned(),
        agent: need(world.get::<AgentId>(agent), "no id").0.clone(),
    };
    Machine {
        running,
        endpoint,
        agent,
        target,
    }
}

impl Machine {
    fn heard(&self) -> String {
        let conversation = self.running.app.world().get::<Conversation>(self.agent);
        format!("{:?}", conversation.map(|it| it.messages()))
    }
}

/// What becomes of the requests at the machine they are for.
#[derive(Clone, Default)]
struct Way {
    /// While there is one.
    linked: Arc<Mutex<Option<Arc<Link>>>>,
    submits: Arc<AtomicUsize>,
    /// The link goes once a submit was taken, before the reply.
    deaf: Arc<AtomicBool>,
    /// Reads wait.
    held: Arc<AtomicBool>,
    edit: Arc<Mutex<Option<fn(Reply) -> Reply>>>,
}

impl Machine {
    /// Lets `peer` in over a real link.
    fn lets_in(&self, peer: &Endpoint, way: &Way) {
        let (grants, client) = (Grants::default(), self.running.client());
        grants.set(Grant {
            peer: peer.id(),
            target: self.target.clone(),
            write: true,
        });
        let (serving, on) = (self.endpoint.clone(), way.clone());
        self.running.runtime.spawn(async move {
            let handler = move |pending: Pending| {
                let (client, way) = (client.clone(), on.clone());
                let reads = pending.request().op.reads();
                async move {
                    while reads && way.held.load(Ordering::SeqCst) {
                        tokio::time::sleep(Duration::from_millis(5)).await;
                    }
                    way.submits.fetch_add(usize::from(!reads), Ordering::SeqCst);
                    let reply = client.ask(reads, Box::new(|| pending.accept())).await;
                    if !reads
                        && way.deaf.load(Ordering::SeqCst)
                        && let Ok(mut linked) = way.linked.lock()
                        && let Some(link) = linked.take()
                    {
                        link.close();
                    }
                    let edit = way.edit.lock().ok().and_then(|edit| *edit);
                    edit.map_or(reply.clone(), |edit| edit(reply))
                }
            };
            serving.serve(grants, handler).await;
        });
        let link = peer.connect(self.endpoint.address());
        let link = need(self.running.runtime.block_on(link).ok(), "no link");
        if let Ok(mut linked) = way.linked.lock() {
            *linked = Some(Arc::new(link));
        }
    }
}

/// How `own` asks its own session, and the machine `other` over the link.
fn reach(own: &str, running: &Running, other: &Machine, way: &Way) -> Reach {
    let (linked, other) = (way.linked.clone(), other.endpoint.id());
    Reach {
        own: own.to_owned(),
        client: running.client(),
        link_to: Arc::new(move |node| linked.lock().ok()?.clone().filter(|_| node == other)),
        runtime: running.runtime.handle().clone(),
        patience: Duration::from_millis(500),
    }
}

fn partner(target: &Target) -> Partner {
    Partner {
        node: target.node.clone(),
        session: target.session.clone(),
        agent: target.agent.clone(),
        name: "its name".to_owned(),
    }
}

/// That the person picked `partner`.
fn picked(partner: &Partner) -> Companion {
    let mut companion = Companion::default();
    companion.pick(Some(partner.clone()));
    companion
}

/// A session whose agent the person picked, from another machine. That one
/// has no session of its own, so its fox is in this one.
struct Seat {
    running: Running,
    way: Way,
    agent: Entity,
    partner: Partner,
    /// Whom they picked as they began to say something.
    began: Companion,
    _laptop: Endpoint,
}

fn seat(answers: &[&str]) -> Seat {
    seat_at(machine(answers))
}

fn seat_at(mut server: Machine) -> Seat {
    let laptop = server.running.runtime.block_on(Endpoint::loopback());
    let (laptop, way) = (need(laptop.ok(), "no endpoint"), Way::default());
    server.lets_in(&laptop, &way);
    let reach = reach(&laptop.id(), &server.running, &server, &way);
    let partner = partner(&server.target);
    add(&mut server.running.app);
    let began = picked(&partner);
    server.running.app.insert_resource(reach);
    server.running.app.insert_resource(began.clone());
    server.running.app.update();
    Seat {
        running: server.running,
        way,
        agent: server.agent,
        partner,
        began,
        _laptop: laptop,
    }
}

impl Seat {
    fn say(&mut self, text: &str) -> Entity {
        let words = need(self.began.words(text), "nobody is picked");
        self.running.app.world_mut().spawn(words).id()
    }

    fn pick(&mut self, partner: Option<Partner>) {
        let world = self.running.app.world_mut();
        world.resource_mut::<Companion>().pick(partner);
        self.running.app.update();
    }

    fn until(&mut self, what: &str, holds: impl Fn(&World) -> bool) {
        let began = Instant::now();
        while !holds(self.running.app.world()) {
            assert!(began.elapsed() < Duration::from_secs(20), "no {what}");
            self.running.app.update();
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    /// What came of `words` once nothing more does.
    fn came_of(&mut self, words: Entity) -> Option<Answer> {
        let over = |world: &World| world.get::<Answer>(words).is_none_or(Answer::is_over);
        self.until("end", over);
        self.running.app.world().get::<Answer>(words).cloned()
    }

    /// How often the agent was told `text`.
    fn heard(&self, text: &str) -> usize {
        let conversation = self.running.app.world().get::<Conversation>(self.agent);
        let said = format!("{:?}", conversation.map(|it| it.messages()));
        said.matches(text).count()
    }
}

fn said(text: &str) -> Option<Answer> {
    Some(Answer::Said(text.to_owned()))
}

#[test]
fn words_reach_the_agent_once_and_have_its_answer() {
    let mut seat = seat(&["first answer", "second answer"]);
    for (text, answer) in [("one", "first answer"), ("two", "second answer")] {
        let words = seat.say(&format!("say {text}"));
        assert_eq!(seat.came_of(words), said(answer));
        assert_eq!(seat.heard(&format!("say {text}")), 1);
    }
    assert_eq!(seat.way.submits.load(Ordering::SeqCst), 2);
}

#[test]
fn words_without_a_receipt_are_uncertain_and_not_sent_again() {
    let mut seat = seat(&["an answer"]);
    seat.way.deaf.store(true, Ordering::SeqCst);
    let words = seat.say("do it");
    let why = seat.came_of(words);
    assert!(
        matches!(&why, Some(Answer::Failed(why)) if why.contains("not known")),
        "{why:?}"
    );
    for _ in 0..50 {
        seat.running.app.update();
    }
    assert_eq!(seat.way.submits.load(Ordering::SeqCst), 1);
    assert_eq!(seat.heard("do it"), 1);
}

/// Also if the person turns back before the answer is there.
#[test]
fn an_answer_is_not_told_once_the_person_turned_away() {
    let mut seat = seat(&["late answer"]);
    seat.way.held.store(true, Ordering::SeqCst);
    let words = seat.say("slow one");
    let agent = seat.agent;
    seat.until("answer", |world| {
        let conversation = world.get::<Conversation>(agent);
        conversation.is_some_and(|it| format!("{:?}", it.messages()).contains("late answer"))
    });
    let partner = seat.partner.clone();
    seat.pick(None);
    seat.pick(Some(partner));
    seat.way.held.store(false, Ordering::SeqCst);
    assert_eq!(seat.came_of(words), None);
    assert_eq!(seat.heard("slow one"), 1);
}

/// Speech can take so long to be written down that they turned away and back
/// meanwhile. It is sent, and its answer is one of before.
#[test]
fn words_of_before_the_person_turned_back_are_sent_and_not_followed() {
    let mut seat = seat(&["an answer"]);
    let partner = seat.partner.clone();
    seat.pick(None);
    seat.pick(Some(partner));
    let words = seat.say("slow words");
    assert_eq!(seat.came_of(words), None);
    assert_eq!(seat.heard("slow words"), 1);
}

/// They were said to the agent that was picked as the person began to speak.
#[test]
fn late_words_still_go_to_their_agent_and_say_only_that_they_failed() {
    let mut seat = seat(&["an answer"]);
    let other = Partner {
        agent: "another".to_owned(),
        ..seat.partner.clone()
    };
    seat.pick(Some(other));
    let words = seat.say("last words");
    assert_eq!(seat.came_of(words), None);
    assert_eq!(seat.heard("last words"), 1);

    seat.partner.agent = "closed".to_owned();
    seat.began = picked(&seat.partner);
    let words = seat.say("to nobody");
    let why = seat.came_of(words);
    assert!(matches!(why, Some(Answer::Failed(_))), "{why:?}");
    assert_eq!(seat.heard("to nobody"), 0);
}

/// Two sessions and a real link between their machines, on this one.
#[test]
fn words_cross_a_link_once_and_each_agent_hears_only_its_own() {
    let mut laptop = machine(&["laptop says", "laptop says more"]);
    let mut server = machine(&["server says", "server says more"]);
    let way = Way::default();
    server.lets_in(&laptop.endpoint, &way);
    let reach = reach(&laptop.endpoint.id(), &laptop.running, &server, &way);
    add(&mut laptop.running.app);
    laptop.running.app.insert_resource(reach);

    let mut say = |to: &Target, text: &str, turn: Option<&Target>| {
        let app = &mut laptop.running.app;
        let pick = |app: &mut App, to: &Target| {
            let mut companion = app.world_mut().resource_mut::<Companion>();
            companion.pick(Some(partner(to)));
            companion.words(text)
        };
        let words = need(pick(app, to), "nobody is picked");
        app.update();
        let words = app.world_mut().spawn(words).id();
        app.update();
        if let Some(turn) = turn {
            pick(app, turn);
        }
        let began = Instant::now();
        loop {
            laptop.running.app.update();
            server.running.app.update();
            let answer = laptop.running.app.world().get::<Answer>(words);
            if answer.is_none_or(Answer::is_over) {
                return answer.cloned();
            }
            assert!(began.elapsed() < Duration::from_secs(20), "no end");
            std::thread::sleep(Duration::from_millis(1));
        }
    };
    let (here, there) = (laptop.target.clone(), server.target.clone());
    assert_eq!(say(&there, "first for server", None), said("server says"));
    assert_eq!(say(&here, "first for laptop", None), said("laptop says"));
    // The person turns away while it is on its way.
    assert_eq!(say(&there, "last for server", Some(&here)), None);
    // Without the link nothing is sent, and it is not sent later.
    let link = way.linked.lock().ok().and_then(|mut link| link.take());
    let why = say(&there, "never", None);
    assert!(
        matches!(&why, Some(Answer::Failed(why)) if why.contains("not reachable")),
        "{why:?}"
    );
    if let Ok(mut linked) = way.linked.lock() {
        *linked = link;
    }
    assert_eq!(
        say(&here, "last for laptop", None),
        said("laptop says more")
    );

    let (heard, other) = (server.heard(), laptop.heard());
    for (text, here) in [
        ("first for server", &heard),
        ("last for server", &heard),
        ("first for laptop", &other),
        ("last for laptop", &other),
    ] {
        assert_eq!(here.matches(text).count(), 1, "{text}: {here}");
    }
    assert!(!heard.contains("for laptop") && !other.contains("for server"));
    assert!(!heard.contains("never") && !other.contains("never"));
}

/// Nothing of them leaves, so nobody has to wonder whether they arrived.
#[test]
fn words_too_long_for_a_link_are_not_sent_and_are_kept() {
    let mut seat = seat(&["an answer"]);
    let home = scratch_home("companion-too-long");
    assert!(std::fs::create_dir_all(home.node()).is_ok());
    seat.running.app.insert_resource(RigHome(home.clone()));
    let long = format!("begin {} end", "é\n".repeat(30_000));
    let words = seat.say(&long);
    let why = seat.came_of(words);
    let Some(Answer::Failed(why)) = why else {
        return assert!(why.is_none(), "{why:?}");
    };
    assert!(why.contains("not sent, as it is too long"), "{why}");
    assert_eq!(seat.way.submits.load(Ordering::SeqCst), 0);
    let kept = std::fs::read_to_string(home.node().join("not-sent.txt"));
    assert!(kept.is_ok_and(|kept| kept.contains(&long)));
    // As much as fits goes, as ever.
    let words = seat.say(&"x".repeat(60_000));
    assert_eq!(seat.came_of(words), said("an answer"));
}

/// The agent took the words in, and a turn that hangs keeps it from beginning.
#[test]
fn words_that_wait_behind_a_turn_that_hangs_are_told_of() {
    let mut seat = seat(&["an answer"]);
    let app = &mut seat.running.app;
    app.add_systems(AgentPass, hold_turn_calls.in_set(Stage::Gate));
    seat.say("first");
    let agent = seat.agent;
    seat.until("turn", |world| world.get::<ActiveTurn>(agent).is_some());
    let words = seat.say("second");
    seat.until("word of them", |world| {
        world.get::<Answer>(words) != Some(&Answer::Waiting)
    });
    let told = seat.running.app.world().get::<Answer>(words);
    assert!(
        matches!(told, Some(Answer::Delayed(why)) if why.contains("still at something else")),
        "{told:?}"
    );
}

#[test]
fn without_links_nothing_is_sent_and_the_person_is_told() {
    let mut seat = seat(&["an answer"]);
    let home = scratch_home("companion-not-sent");
    assert!(std::fs::create_dir_all(home.node()).is_ok());
    seat.running.app.insert_resource(RigHome(home.clone()));
    // The link is gone, and then there is nothing to send it with at all.
    if let Ok(mut linked) = seat.way.linked.lock() {
        *linked = None;
    }
    let words = seat.say("over no link");
    let why = seat.came_of(words);
    assert!(
        matches!(&why, Some(Answer::Failed(why)) if why.contains("not reachable. It is in")),
        "{why:?}"
    );
    seat.running.app.world_mut().remove_resource::<Reach>();
    let words = seat.say("hello");
    let why = seat.came_of(words);
    assert!(matches!(why, Some(Answer::Failed(_))), "{why:?}");
    assert_eq!(seat.heard("hello"), 0);
    let kept = std::fs::read_to_string(home.node().join("not-sent.txt"));
    assert_eq!(kept.ok().as_deref(), Some("over no link\nhello\n"));
}

#[test]
fn a_page_picks_any_agent_and_33_is_none_of_them() {
    let mut seat = seat(&["an answer"]);
    let choice = seat.running.app.world().resource::<Choice>().clone();
    let node = seat.partner.node.clone();
    let own = |agent: &str| Target {
        node: node.clone(),
        session: "session".to_owned(),
        agent: agent.to_owned(),
    };
    let server = Target {
        node: "server".to_owned(),
        ..own("orchestrator")
    };
    for (target, picks) in [
        (own("orchestrator"), false),
        (own("a"), true),
        // The 33 of another machine is an agent like any other here.
        (server, true),
        (own("orchestrator"), false),
    ] {
        choice.pick(target.clone(), "its name".to_owned());
        seat.running.app.update();
        let companion = seat.running.app.world().resource::<Companion>();
        assert_eq!(!companion.is_33(), picks, "{target:?}");
        assert_eq!(choice.now(|_| true), Some(target.clone()));
        // Without 33 in the list nobody is told of but whom the person picked.
        assert_eq!(choice.now(|_| false), picks.then_some(target));
    }
}

#[test]
fn who_was_picked_is_picked_after_a_restart() {
    let store = MemoryStore::default();
    let start = || {
        let (mut app, wakes) = app_on(&store);
        app.add_plugins((AgentPlugin, SessionLogPlugin));
        add(&mut app);
        app.finish();
        app.update();
        (app, wakes)
    };
    let partner = Partner {
        node: "server".to_owned(),
        ..Partner::default()
    };
    let (mut app, _wakes) = start();
    let agent = need(first_agent(app.world_mut()), "no agent");
    let typed = Message::user("something, so that the session is kept");
    let mut conversation = need(
        app.world_mut().get_mut::<Conversation>(agent),
        "no conversation",
    );
    conversation.push(typed);
    app.insert_resource(picked(&partner));
    app.update();
    app.update();
    drop(app);
    let (app, _wakes) = start();
    let companion = app.world().resource::<Companion>();
    assert_eq!(companion.partner(), Some(&partner));
}

fn row(kind: RowKind, text: &str) -> Row {
    Row {
        id: text.to_owned(),
        kind,
        text: text.to_owned(),
        by: None,
        call: None,
        cut: false,
        sent: (text == "mine").then(|| "it".to_owned()),
    }
}

#[test]
fn an_answer_ends_with_its_turn_or_where_somebody_else_speaks() {
    use RowKind::{Agent, Kept, Notice, Report, User, Waiting};
    let end = |text: &str| Found::End(Answer::Said(text.to_owned()));
    let fails = |found| matches!(found, Found::End(Answer::Failed(_)));
    let of = |works, rows: &[(RowKind, &str)]| {
        let rows = rows.iter().map(|(kind, text)| row(*kind, text));
        answer(&rows.collect::<Vec<_>>(), "it", works)
    };
    let mine = (User, "mine");
    let before = (Agent, "not it");
    assert_eq!(of(false, &[(User, "x"), before]), Found::Nowhere);
    assert_eq!(of(true, &[before, (Waiting, "mine")]), Found::Waits);
    assert_eq!(of(false, &[before, mine]), Found::Nothing);
    assert_eq!(of(true, &[mine]), Found::Nothing);
    let so_far = Found::SoFar("a".to_owned());
    assert_eq!(of(true, &[mine, (Agent, "a")]), so_far);
    assert_eq!(of(false, &[mine, (Agent, "a"), (Agent, "b")]), end("a\nb"));
    for other in [User, Report] {
        let next = (other, "next");
        let rows = [mine, (Agent, "a"), next, (Agent, "not it")];
        assert_eq!(of(true, &rows), end("a"));
        assert!(fails(of(true, &[mine, next, (Agent, "not it")])));
    }
    // The turn failed, and the next one has an answer.
    let rows = [mine, (Notice, "failed"), (User, "b"), (Agent, "not it")];
    assert!(fails(of(false, &rows)));
    assert!(fails(of(false, &[(Kept, "mine")])));
    // It failed before an answer, and a note has the place of the message.
    let note = Row {
        kind: Notice,
        text: "Not answered: no model.\nYou wrote: mine".to_owned(),
        ..row(User, "mine")
    };
    let why = Found::End(Answer::Failed("Not answered: no model.".to_owned()));
    let later = [row(User, "next"), row(Agent, "not it")];
    for works in [false, true] {
        assert_eq!(answer(std::slice::from_ref(&note), "it", works), why);
        let rows: Vec<_> = [note.clone()].into_iter().chain(later.clone()).collect();
        assert_eq!(answer(&rows, "it", works), why);
    }
}

/// Says something, and has the rows that are read of it changed by `edit` once
/// it is answered.
fn edited(edit: fn(Reply) -> Reply) -> Option<Answer> {
    let mut seat = seat(&["its answer"]);
    seat.way.held.store(true, Ordering::SeqCst);
    if let Ok(mut way) = seat.way.edit.lock() {
        *way = Some(edit);
    }
    let words = seat.say("something");
    let agent = seat.agent;
    seat.until("answer", |world| {
        let conversation = world.get::<Conversation>(agent);
        conversation.is_some_and(|it| format!("{:?}", it.messages()).contains("its answer"))
            && world.get::<ActiveTurn>(agent).is_none()
    });
    seat.way.held.store(false, Ordering::SeqCst);
    seat.came_of(words)
}

/// A long answer can push the person's words out of the newest rows.
#[test]
fn words_above_the_newest_rows_are_looked_for() {
    let answer = edited(|reply| match reply {
        Reply::Snapshot {
            through,
            turn,
            first,
            mut rows,
        } => {
            let above = rows.len().saturating_sub(1);
            rows.drain(..above);
            let first = first + above;
            Reply::Snapshot {
                through,
                turn,
                first,
                rows,
            }
        }
        other => other,
    });
    assert_eq!(answer, said("its answer"));
}

#[test]
fn what_never_comes_is_given_up_with_words() {
    fn rows(reply: Reply, change: impl Fn(&mut Vec<Row>)) -> Reply {
        match reply {
            Reply::Snapshot {
                through,
                turn,
                first,
                mut rows,
            } => {
                change(&mut rows);
                Reply::Snapshot {
                    through,
                    turn,
                    first,
                    rows,
                }
            }
            other => other,
        }
    }
    let unnamed = edited(|reply| {
        rows(reply, |rows| {
            rows.iter_mut().for_each(|row| row.sent = None)
        })
    });
    let silent = edited(|reply| {
        // As if it had only run a tool.
        rows(reply, |rows| {
            let answers = rows.iter_mut().filter(|row| row.kind == RowKind::Agent);
            answers.for_each(|row| row.kind = RowKind::Tool)
        })
    });
    for (answer, why) in [(unnamed, "not found here"), (silent, "gave no answer")] {
        assert!(
            matches!(&answer, Some(Answer::Failed(said)) if said.contains(why)),
            "{answer:?}"
        );
    }
}

/// The turn failed for good, so nothing else comes.
#[test]
fn words_that_are_given_back_in_a_note_end_with_its_first_line() {
    let answer = edited(|reply| match reply {
        Reply::Snapshot {
            through,
            turn,
            first,
            mut rows,
        } => {
            rows.retain(|row| row.sent.is_some());
            for row in &mut rows {
                row.kind = RowKind::Notice;
                row.text = format!("Not answered: no model.\nYou wrote: {}", row.text);
            }
            Reply::Snapshot {
                through,
                turn,
                first,
                rows,
            }
        }
        other => other,
    });
    let why = Answer::Failed("Not answered: no model.".to_owned());
    assert_eq!(answer, Some(why));
}

/// The model really fails, and the agent is at another machine. The fox has the
/// reason at once and not the words, which go to no model later.
#[test]
fn a_model_that_fails_is_told_of_with_its_reason() {
    let fails = vec![MockStreamEvent::Error(MockError::request(
        "this model is gone",
    ))];
    let model = Model::from_stream_turns([fails, reply("an answer")]);
    let mut seat = seat_at(machine_with(model));
    let words = seat.say("the first words");
    let why = seat.came_of(words);
    let why = match &why {
        Some(Answer::Failed(why)) => why.as_str(),
        _ => "",
    };
    assert!(
        why.starts_with("Not answered: ") && why.contains("this model is gone"),
        "{why}"
    );
    assert!(!why.contains("the first words"), "{why}");
    let words = seat.say("the next words");
    assert_eq!(seat.came_of(words), said("an answer"));
    assert_eq!(seat.heard("the first words"), 0);
}

/// A session of another machine for the tests of the tab, which asks it over a real
/// link for as long as `stands`.
pub(crate) struct Other {
    pub(crate) running: Running,
    pub(crate) target: Target,
    _laptop: Endpoint,
}

/// How the tab of `own` asks its own session, by `client`, and the other machine, which
/// it knows by the pairing `pairing`.
pub(crate) fn other(
    (own, pairing): (String, String),
    client: Client,
    runtime: Handle,
    answers: &[&str],
    stands: impl Fn() -> bool + Send + Sync + 'static,
) -> (Other, Reach) {
    let server = machine(answers);
    let laptop = server.running.runtime.block_on(Endpoint::loopback());
    let (laptop, way) = (need(laptop.ok(), "no endpoint"), Way::default());
    server.lets_in(&laptop, &way);
    let linked = way.linked;
    let reach = Reach {
        own,
        client,
        link_to: Arc::new(move |node| {
            let linked = linked.lock().ok()?.clone();
            linked.filter(|_| node == pairing && stands())
        }),
        runtime,
        patience: PATIENCE,
    };
    let other = Other {
        running: server.running,
        target: server.target,
        _laptop: laptop,
    };
    (other, reach)
}
